"""Code mode: output-prediction rows whose gold value comes from running the code in the sandbox."""

from __future__ import annotations

import ast
import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from posttrain.synth.check import extract_final
from posttrain.synth.config import SandboxSettings, SynthConfig
from posttrain.synth.controller import resolve_teacher_roles
from posttrain.synth.log import log
from posttrain.synth.merge import user_fingerprint
from posttrain.synth.meta import build_meta, domain_spec, flatten_meta_for_sidecar
from posttrain.synth.sandbox import SandboxResult, run_python
from posttrain.synth.teachers import ClientFactory, RoleClients, judge_reasoning_supports_final, prompt_hash
from posttrain.synth.template import load_known_question_fingerprints
from posttrain.synth.writer import RunWriter

MAX_GOLD_CHARS = 300
MAX_PUZZLE_TRIES_PER_ROW = 3
# Two hash seeds: a value that depends on set or dict-of-str hash order differs between them.
HASH_SEEDS = ("1", "2")

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_CALL_LINE_RE = re.compile(r"(?im)^\s*Call:\s*(f\(.*\))\s*$")
_FORBIDDEN_NAMES = frozenset(
    {"open", "exec", "eval", "compile", "input", "print", "globals", "locals", "vars",
     "getattr", "setattr", "delattr", "__import__", "breakpoint", "id", "hash", "object"}
)

GENERATOR_SYSTEM = "You write short Python functions for code-reasoning practice."
SOLVER_SYSTEM = (
    "You predict what Python code returns by tracing it carefully, step by step. "
    "Show the key intermediate values and how they produce the result in at most 25 lines. The last line MUST be exactly: Final: <Python literal>"
)

Runner = Callable[..., SandboxResult]


def _generator_prompt(topic: str, twist: str, difficulty: str, hint: str) -> str:
    return (
        f"Write one self-contained Python function named f.\n"
        f"Topic: {topic}. It {twist}. Difficulty: {difficulty} ({hint}).\n\n"
        "Rules:\n"
        "- No imports, no I/O, no printing, no randomness, no time, no global state.\n"
        "- Deterministic and finishes instantly for the call you give.\n"
        "- Returns only int, float, str, bool, None, list, tuple or dict values (never a set).\n"
        "- The result should not be obvious at a glance: tracing it must take real steps.\n\n"
        "Reply with exactly a fenced python block holding f, then one line:\n"
        "Call: f(<literal arguments>)"
    )


def build_solver_question(code: str, call: str) -> str:
    """The training prompt: the code, the call, and the answer format."""
    return (
        "What does the following Python code return for the call below? "
        "Trace the execution step by step.\n\n"
        f"```python\n{code.strip()}\n```\n\n"
        f"Call: {call}\n\n"
        "End with one line: Final: <the return value as a Python literal>"
    )


def parse_puzzle(reply: str) -> tuple[str, str] | str:
    """``(code, call)`` from the generator's reply, or a rejection reason."""
    block = _CODE_BLOCK_RE.search(reply or "")
    call_match = _CALL_LINE_RE.search(reply or "")
    if not block or not call_match:
        return "puzzle_format"
    code, call = block.group(1).strip(), call_match.group(1).strip()
    try:
        tree = ast.parse(code)
        call_tree = ast.parse(call, mode="eval")
    except SyntaxError:
        return "puzzle_syntax"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom | ast.Global | ast.Nonlocal):
            return "puzzle_forbidden"
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            return "puzzle_forbidden"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return "puzzle_forbidden"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "f" for n in tree.body):
        return "puzzle_no_f"
    if any(not isinstance(n, ast.FunctionDef) for n in tree.body):
        return "puzzle_top_level_code"
    body = call_tree.body
    if not (isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id == "f"):
        return "puzzle_bad_call"
    try:
        for arg in [*body.args, *(kw.value for kw in body.keywords)]:
            ast.literal_eval(arg)
    except ValueError:
        return "puzzle_bad_call"
    return code, call


def execute_gold(
    code: str, call: str, *, settings: SandboxSettings, runner: Runner = run_python
) -> tuple[Any, str] | str:
    """``(value, repr)`` of ``call`` run in the sandbox under two hash seeds, or a rejection reason."""
    script = f"{code}\n\nimport sys\nsys.stdout.write(repr({call}))\n"
    outputs = []
    for hash_seed in HASH_SEEDS:
        result = runner(script, settings=settings, env={"PYTHONHASHSEED": hash_seed})
        if result.status != "ok":
            return f"exec_{result.status}"
        outputs.append(result.stdout)
    if outputs[0] != outputs[1]:
        return "exec_nondeterministic"
    text = outputs[0]
    if len(text) > MAX_GOLD_CHARS:
        return "gold_too_long"
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return "gold_not_literal"
    return value, text


def check_predicted_output(assistant: str, gold_repr: str) -> dict[str, Any]:
    """Exact check: the ``Final:`` literal equals the executed value (type included, via repr)."""
    final = extract_final(assistant)
    base = {"method": "exec_output", "final": final}
    if final is None:
        return {**base, "ok": False, "verdict": "mismatch", "detail": "no Final: line"}
    try:
        predicted = ast.literal_eval(final.strip().strip("`"))
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return {**base, "ok": False, "verdict": "mismatch", "detail": "final_not_literal"}
    ok = repr(predicted) == repr(ast.literal_eval(gold_repr))
    detail = f"final={final!r} gold={gold_repr!r}" if ok else "gold_mismatch"
    return {**base, "ok": ok, "verdict": "match" if ok else "mismatch", "detail": detail}


def has_trace(assistant: str) -> bool:
    """True when steps precede a single ``Final:`` line that closes the reply."""
    trace, _, last = assistant.strip().rpartition("\n")
    return bool(trace.strip()) and last.startswith("Final:") and extract_final(trace) is None


def validate_code_release(train: Sequence[Mapping[str, Any]], sidecar: Sequence[Mapping[str, Any]]) -> None:
    """Raise ValueError unless every train row is a kept attempt that traces to the executed value."""
    kept = {
        (str(a.get("id") or ""), str(a.get("question") or ""), str(a.get("assistant") or "")): a
        for a in sidecar if a.get("kept")
    }
    errors = []
    for row in train:
        rid = str(row.get("id") or "")
        user, assistant = (str(turn.get("content") or "") for turn in row["messages"])
        attempt = kept.get((rid, user, assistant))
        if attempt is None:
            errors.append(f"{rid}: no matching kept sidecar attempt")
            continue
        try:
            matches = check_predicted_output(assistant, str(attempt.get("gold") or ""))["ok"]
        except (ValueError, SyntaxError):
            errors.append(f"{rid}: gold is not a Python literal")
            continue
        if not matches:
            errors.append(f"{rid}: Final does not equal the executed value")
        elif not has_trace(assistant):
            errors.append(f"{rid}: Final answer without a trace")
    if errors:
        raise ValueError(
            "code release validation failed: " + "; ".join(errors[:10])
            + ". Drop these rows and publish the reviewed set with --replace."
        )


def _draw_puzzle(
    roles: RoleClients, *, rng: random.Random, spec: Mapping[str, Any]
) -> dict[str, Any]:
    topic = rng.choice(list(spec.get("topics") or ["general"]))
    twist = rng.choice(list(spec.get("twists") or ["uses a loop"]))
    hints = dict(spec.get("difficulty_hints") or {})
    difficulty = rng.choice(sorted(hints) or ["medium"])
    msgs = [
        {"role": "system", "content": GENERATOR_SYSTEM},
        {"role": "user", "content": _generator_prompt(topic, twist, difficulty, hints.get(difficulty, ""))},
    ]
    reply, teacher = roles.call("question", msgs)
    return {"topic": topic, "twist": twist, "difficulty": difficulty, "reply": reply,
            "teacher": teacher, "prompt_hash": prompt_hash(msgs)}


def generate_code(
    *,
    domain: str,
    cfg: SynthConfig,
    roles: RoleClients,
    writer: RunWriter,
    known_paths: Sequence[Path] | None = None,
    runner: Runner = run_python,
    factory: ClientFactory | None = None,
) -> dict[str, Any]:
    """Write ``cfg.limits.n`` solved output-prediction rows (or stop after a bounded number of tries).
    ``known_paths`` are snapshots of earlier sidecars, taken before ``writer`` truncated them. Under
    ``limits.teacher_fanout`` every fan-out teacher solves each puzzle and every passing attempt is kept
    in the sidecar; the first one is the SFT row."""
    spec = domain_spec(domain)
    rng = random.Random(cfg.limits.seed * 1_000_003 + cfg.limits.offset)
    known = load_known_question_fingerprints(list(known_paths or []))
    teacher_names: set[str] = set()
    reject_reasons: Counter[str] = Counter()
    rows_done = 0
    fanout = bool(cfg.limits.teacher_fanout)
    solvers = resolve_teacher_roles(roles, cfg, factory)
    for row_i in range(cfg.limits.n * MAX_PUZZLE_TRIES_PER_ROW):
        if rows_done >= cfg.limits.n:
            break
        puzzle = _draw_puzzle(roles, rng=rng, spec=spec)
        teacher_names.add(puzzle["teacher"]["name"])
        parsed = parse_puzzle(puzzle["reply"])
        gold = parsed if isinstance(parsed, str) else execute_gold(*parsed, settings=cfg.sandbox, runner=runner)
        if isinstance(gold, str):
            reject_reasons[gold] += 1
            log(f"code try={row_i} rejected puzzle: {gold}")
            continue
        code, call = parsed
        gold_repr = gold[1]
        question = build_solver_question(code, call)
        fp = user_fingerprint({"question": question})
        if fp in known:
            reject_reasons["duplicate"] += 1
            continue
        rid = f"{domain}-{fp[:10]}"
        meta = build_meta(
            domain=domain, mode="code", question=question, gold=gold_repr,
            topic=puzzle["topic"], difficulty=puzzle["difficulty"],
            task_type="output_prediction", answer_type="python_literal",
            extra={"twist": puzzle["twist"]},
        )
        log(f"seed {rows_done + 1}/{cfg.limits.n} {rid}: gold={gold_repr!r} topic={puzzle['topic']}")
        wrote_train = False
        for teacher_spec, solver_roles in solvers:
            for sample_i in range(max(1, cfg.limits.samples)):
                msgs = [{"role": "system", "content": SOLVER_SYSTEM}, {"role": "user", "content": question}]
                assistant, solver = solver_roles.call("reasoning", msgs)
                teacher_names.add(solver["name"])
                check = check_predicted_output(assistant, gold_repr)
                teachers = {"question": puzzle["teacher"], "reasoning": solver}
                if check["ok"] and not has_trace(assistant):
                    check.update(ok=False, detail="missing_trace")
                if check["ok"] and cfg.limits.judge:
                    judge = judge_reasoning_supports_final(solver_roles, question=question, assistant=assistant)
                    teachers["judge"] = judge.pop("teacher")
                    teacher_names.add(teachers["judge"]["name"])
                    check["judge"] = judge
                    if not judge["ok"]:
                        check.update(ok=False, detail="unsupported_trace")
                log(f"{rid} sample={sample_i} {'KEEP' if check['ok'] else 'REJECT'} final={check['final']!r}")
                if not check["ok"]:
                    reject_reasons[str(check["detail"])] += 1
                side = {
                    "id": rid, "mode": "code", "domain": domain, "kept": check["ok"] and (fanout or not wrote_train),
                    "sample": sample_i, **({"teacher": teacher_spec.name} if fanout else {}), "check": check,
                    "teachers": teachers,
                    "source": {"generator": puzzle["teacher"]["name"]},
                    "prompt_hash": puzzle["prompt_hash"], "question": question, "gold": gold_repr,
                    "code": code, "call": call, "assistant": assistant,
                    **flatten_meta_for_sidecar(meta),
                }
                train_row = None
                if side["kept"] and not wrote_train:
                    train_row = {"id": rid, "messages": [{"role": "user", "content": question},
                                                         {"role": "assistant", "content": assistant}]}
                    wrote_train = True
                    known.add(fp)
                writer.write(train_row=train_row, sidecar=side)
                if check["ok"] and not cfg.limits.sample_all:
                    break
            if wrote_train and not fanout and not cfg.limits.sample_all:
                break
        rows_done += 1
    log(
        f"done domain={domain} kept={writer.kept} attempted={writer.attempted} "
        f"rejects={dict(reject_reasons.most_common(6))}"
    )
    return {
        "domain": domain,
        "mode": "code",
        "kept": writer.kept,
        "attempted": writer.attempted,
        "teachers": sorted(teacher_names),
        "reject_reasons": dict(reject_reasons),
        "source_note": "teacher-written functions; gold values from sandboxed execution",
    }
