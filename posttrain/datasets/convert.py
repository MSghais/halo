#!/usr/bin/env python3
"""Convert Hub rows into Halo messages / seeds / preference JSONL.

Output lands under gitignored datasets/out/. Do NOT flip catalog halo_ready until
validate.py PASSes on the converted file.

    
    uv sync --group local
    uv run --group local python datasets/convert.py --entry instruct_alpaca -n 200
    uv run --group local python datasets/convert.py --entry math_metamath -n 200
    uv run --group local python datasets/convert.py --entry math_gsm8k_train -n 200
    uv run --group local python datasets/validate.py --entry instruct_alpaca --fixtures-only

Agent traces (train.format: claude_code_events) — one Hub session file per row, -n = files:
    uv run --group local python datasets/convert.py --entry agent_mimo_cc_traces -n 0
    uv run --group local python datasets/convert.py --entry agent_security_audits -n 300 \
        --max-tool-result-chars 1500 --max-total-chars 24000

Agent traces (train.format: tool_messages) — one Hub row of chat turns per row, -n = rows kept:
    uv run --group local python datasets/convert.py --entry agent_toucan_sft -n 5000 \
        --max-total-chars 24000

Harbor inventories (format: harbor) — instruction-only seeds by default:
    uv run --group local python datasets/convert.py --entry ultracyber -n 200
    uv run --group local python datasets/convert.py --entry ultraterminal_hard -n 200 --with-solution

Preference pairs (format: preference_pairs) — requires a checker command:
    uv run --group local python datasets/convert.py --entry cyber_vuln_dpo -n 50 \\
        --checker 'python checkers/keep_all.py'
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import itertools
import json
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    print("PyYAML required", file=sys.stderr)
    raise SystemExit(2) from None

DATASETS_DIR = Path(__file__).resolve().parent
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

import agent_traces  # noqa: E402
import catalog_lib  # noqa: E402
import contamination  # noqa: E402
import harbor as harbor_mod  # noqa: E402
import prepare as prepare_mod  # noqa: E402

OUT_DIR = DATASETS_DIR / "out"
REVIEW_REQUIRED = "review_required"
DEFAULT_SCORE_SLICE_CAP = 50_000

load_catalog = catalog_lib.load_catalog


def entry_by_id(catalog: dict, entry_id: str) -> dict:
    hit = next((e for e in catalog.get("entries") or [] if e.get("id") == entry_id), None)
    if hit is None:
        raise KeyError(entry_id)
    return hit


def alpaca_to_messages(row: dict) -> dict[str, Any]:
    instruction = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    output = (row.get("output") or "").strip()
    if inp:
        user = f"{instruction}\n\n{inp}" if instruction else inp
    else:
        user = instruction
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": output},
        ]
    }


def metamath_to_messages(row: dict) -> dict[str, Any]:
    query = (row.get("query") or row.get("question") or "").strip()
    response = (row.get("response") or row.get("answer") or "").strip()
    return {
        "messages": [
            {"role": "user", "content": query},
            {"role": "assistant", "content": response},
        ]
    }


def gsm8k_to_messages(row: dict) -> dict[str, Any]:
    question = (row.get("question") or "").strip()
    answer = (row.get("answer") or "").strip()
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def _medicine_tasks():
    path = DATASETS_DIR.parent / "hub" / "tasks" / "medicine" / "utils.py"
    spec = importlib.util.spec_from_file_location("medicine_task_utils", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_MEDICINE = None


def medicine_tasks():
    global _MEDICINE
    if _MEDICINE is None:
        _MEDICINE = _medicine_tasks()
    return _MEDICINE


def _mcq_messages(builder, row: dict) -> dict[str, Any]:
    messages = builder(row)
    if not messages:
        return {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]}
    return {"messages": messages}


def med_medmcqa_to_messages(row: dict) -> dict[str, Any]:
    return _mcq_messages(medicine_tasks().medmcqa_messages, row)


def med_medqa_to_messages(row: dict) -> dict[str, Any]:
    return _mcq_messages(medicine_tasks().medqa_messages, row)


def med_frenchmedmcqa_to_messages(row: dict) -> dict[str, Any]:
    return _mcq_messages(medicine_tasks().french_messages, row)


CONVERTERS: dict[str, Callable[[dict], dict[str, Any]]] = {
    "instruct_alpaca": alpaca_to_messages,
    "math_metamath": metamath_to_messages,
    "math_gsm8k_train": gsm8k_to_messages,
    "med_medmcqa": med_medmcqa_to_messages,
    "med_medqa": med_medqa_to_messages,
    "med_frenchmedmcqa": med_frenchmedmcqa_to_messages,
}


ROLE_ALIASES = {"human": "user", "gpt": "assistant"}


def converter_from_spec(spec: dict) -> Callable[[dict], dict[str, Any]]:
    """Build a converter from a catalog ``train.convert`` block.

    ``kind: columns`` maps a ``user`` and an ``assistant`` column (``system`` optional).
    ``kind: messages`` reads a list of turns from ``column``; ``role_key`` / ``content_key``
    name the turn fields and ``system_column`` prepends a row-level system prompt.
    ``max_total_chars`` (either kind) drops a longer row whole instead of truncating it.
    Raises ValueError on an unknown kind; a row missing a mapped column raises KeyError.
    """
    kind = spec.get("kind")
    if kind == "columns":

        def turns(row: dict) -> list[tuple[str, str]]:
            system = [("system", row[spec["system"]])] if spec.get("system") else []
            return system + [("user", row[spec["user"]]), ("assistant", row[spec["assistant"]])]

    elif kind == "messages":

        def turns(row: dict) -> list[tuple[str, str]]:
            role_key = spec.get("role_key", "role")
            content_key = spec.get("content_key", "content")
            system = [("system", row[spec["system_column"]])] if spec.get("system_column") else []
            return system + [(t[role_key], t[content_key]) for t in row[spec.get("column", "messages")]]

    else:
        raise ValueError(f"unknown convert.kind {kind!r}; use 'columns' or 'messages'")

    limit = spec.get("max_total_chars")

    def convert(row: dict) -> dict[str, Any]:
        messages = []
        for role, content in turns(row):
            role = ROLE_ALIASES.get(role, role)
            content = (content or "").strip()
            if role == "system" and not content:
                continue
            if role not in ("system", "user", "assistant") or not content:
                return {"messages": []}
            messages.append({"role": role, "content": content})
        too_long = limit and sum(len(m["content"]) for m in messages) > limit
        if too_long or not messages or messages[-1]["role"] != "assistant":
            return {"messages": []}
        return {"messages": messages}

    return convert


SPECIAL_CONVERT_KINDS = frozenset({"harbor", "preference_pairs", "score_slice", "finance_filings_split"})


def detect_converter(entry: dict) -> Callable[[dict], dict[str, Any]]:
    eid = entry.get("id")
    train = entry.get("train") or {}
    spec = train.get("convert") or {}
    kind = str(spec.get("kind") or "").strip()
    fmt = str(train.get("format") or "").strip()
    if kind in SPECIAL_CONVERT_KINDS or fmt in {"harbor", "preference_pairs"}:
        raise ValueError(
            f"entry {eid!r} uses specialized convert kind {kind or fmt!r}; "
            "call convert_entry / convert_harbor / convert_preference_pairs / convert_score_slice"
        )
    if spec:
        return converter_from_spec(spec)
    if eid in CONVERTERS:
        return CONVERTERS[eid]
    if fmt == "alpaca":
        return alpaca_to_messages
    if eid and "gsm8k" in eid:
        return gsm8k_to_messages
    if eid and "metamath" in eid:
        return metamath_to_messages
    raise ValueError(f"no converter for entry {eid!r} (format={fmt!r})")


def iter_rows(
    hf_path: str,
    *,
    split: str,
    subset: str | None,
    revision: str | None = None,
    data_files: str | list[str] | None = None,
    json_columns: list[str] | None = None,
) -> Iterator[dict]:
    """Stream Hub rows one at a time; ``data_files`` reads only those repo files.

    ``json_columns`` reads those columns as untyped JSON, for a JSONL source whose nested
    schema changes between rows (the builder cannot cast it to the first rows' schema).
    """
    from datasets import Features, Json, load_dataset

    kwargs: dict[str, Any] = {"path": hf_path, "split": split, "streaming": True}
    if revision:
        kwargs["revision"] = revision
    if subset:
        kwargs["name"] = subset
    if data_files:
        kwargs["data_files"] = data_files
    if json_columns:
        kwargs["features"] = Features({col: Json() for col in json_columns})
    for row in load_dataset(**kwargs):
        yield dict(row)


def stream_rows(
    hf_path: str,
    *,
    split: str,
    subset: str | None,
    n: int | None,
    revision: str | None = None,
    json_columns: list[str] | None = None,
) -> list[dict]:
    rows = iter_rows(hf_path, split=split, subset=subset, revision=revision, json_columns=json_columns)
    return list(itertools.islice(rows, n))


def benchmark_index(sources: list[dict]) -> contamination.BenchmarkIndex:
    """Index every item of each ``convert.exclude_overlap`` source; a load failure raises."""
    index = contamination.BenchmarkIndex()
    for src in sources:
        rows = stream_rows(src["hf_path"], split=src.get("split") or "test", subset=src.get("subset"), n=None)
        for i, row in enumerate(rows):
            index.add(src["hf_path"], i, contamination.item_text(row))
    return index


class _TraceSplitWriter:
    """Writes rendered traces to ``<id>.messages.jsonl`` (train), ``<id>.heldout.messages.jsonl``
    and a line-aligned ``<id>.index.jsonl``, then the ``<id>.messages.meta.json`` summary.

    The held-out split hashes each trace's source id, so it is stable across runs and ``-n``.
    """

    def __init__(
        self,
        entry_id: str,
        out_dir: Path,
        *,
        opts: agent_traces.RenderOptions,
        heldout_frac: float,
        overlap: contamination.BenchmarkIndex | None,
    ) -> None:
        self.entry_id = entry_id
        self.out_dir = out_dir
        self.opts = opts
        self.heldout_frac = heldout_frac
        self.overlap = overlap
        self.out_path = out_dir / f"{entry_id}.messages.jsonl"
        self.heldout_path = out_dir / f"{entry_id}.heldout.messages.jsonl"
        self.index_path = out_dir / f"{entry_id}.index.jsonl"
        self.counts = {
            "train": 0,
            "heldout": 0,
            "skipped_empty": 0,
            "skipped_too_long": 0,
            "skipped_error": 0,
            "skipped_filter": 0,
            "dropped_overlap": 0,
        }
        self.totals = {"tool_calls": 0, "tool_errors": 0, "truncated_results": 0}
        self.teachers: set[str] = set()

    def __enter__(self) -> _TraceSplitWriter:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._files = contextlib.ExitStack()
        self._train = self._files.enter_context(self.out_path.open("w", encoding="utf-8"))
        self._held = self._files.enter_context(self.heldout_path.open("w", encoding="utf-8"))
        self._index = self._files.enter_context(self.index_path.open("w", encoding="utf-8"))
        return self

    def __exit__(self, *exc: object) -> None:
        self._files.close()

    @property
    def written(self) -> int:
        return self.counts["train"] + self.counts["heldout"]

    def skip(self, reason: str) -> None:
        self.counts[reason] += 1

    def write(
        self,
        source_id: str,
        category: str | None,
        messages: list[dict[str, str]],
        stats: agent_traces.SessionStats,
    ) -> None:
        if not messages:
            too_long = self.opts.max_total_chars and stats.total_chars > self.opts.max_total_chars
            self.skip("skipped_too_long" if too_long else "skipped_empty")
            return
        row = {"messages": messages}
        if self.overlap is not None and self.overlap.match(contamination.row_text(row)):
            self.skip("dropped_overlap")
            return
        split = "heldout" if agent_traces.heldout_bucket(source_id, self.heldout_frac) else "train"
        (self._held if split == "heldout" else self._train).write(json.dumps(row, ensure_ascii=False) + "\n")
        # Side index kept out of the training JSONL so mixes keep one column.
        self._index.write(
            json.dumps(
                {
                    "split": split,
                    "source": source_id,
                    "category": category,
                    "teacher_models": sorted(stats.teacher_models),
                    "n_turns": len(messages),
                    "n_tool_calls": stats.n_tool_calls,
                    "n_tool_errors": stats.n_tool_errors,
                    "tools": stats.tool_names,
                    "chars": stats.total_chars,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        self.counts[split] += 1
        self.totals["tool_calls"] += stats.n_tool_calls
        self.totals["tool_errors"] += stats.n_tool_errors
        self.totals["truncated_results"] += stats.n_truncated_results
        self.teachers |= stats.teacher_models

    def write_meta(self, source: dict) -> Path:
        meta = {
            "entry_id": self.entry_id,
            **source,
            "counts": self.counts,
            "totals": self.totals,
            "teacher_models": sorted(self.teachers),
            "render": {
                "keep_thinking": self.opts.keep_thinking,
                "max_tool_result_chars": self.opts.max_tool_result_chars,
                "max_total_chars": self.opts.max_total_chars,
                "heldout_frac": self.heldout_frac,
            },
            "output": str(self.out_path),
            "heldout_output": str(self.heldout_path),
            "index_output": str(self.index_path),
            "halo_ready_note": (
                "Train JSONL only. Never mix the heldout JSONL into dataset:. Flip halo_ready "
                "only after validate.py --entry PASSes (token_length needs --config)."
            ),
        }
        meta_path = self.out_dir / f"{self.entry_id}.messages.meta.json"
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(meta, indent=2, sort_keys=True))
        return self.out_path


def convert_agent_traces(
    entry: dict,
    *,
    n: int | None,
    out_dir: Path,
    opts: agent_traces.RenderOptions,
    heldout_frac: float,
) -> Path:
    """One Hub session file → one messages row; ``n`` counts session files."""
    train = entry["train"]
    repo = train["hf_path"]
    patterns = list(train.get("files") or ["**/*.jsonl"])
    files, sha = agent_traces.resolve_hub_files(
        repo, patterns=patterns, n=n, revision=train.get("revision")
    )
    exclude = _convert_spec(entry).get("exclude_overlap")
    overlap = benchmark_index(exclude) if exclude else None
    with _TraceSplitWriter(
        entry["id"], out_dir, opts=opts, heldout_frac=heldout_frac, overlap=overlap
    ) as writer:
        for fname in files:
            try:
                events = agent_traces.read_events(agent_traces.download_file(repo, fname, revision=sha))
                messages, stats = agent_traces.events_to_messages(events, opts)
            except Exception as exc:  # noqa: BLE001
                print(f"skip {fname}: {exc}", file=sys.stderr)
                writer.skip("skipped_error")
                continue
            writer.write(fname, str(Path(fname).parent), messages, stats)
    return writer.write_meta(
        {
            "hf_path": repo,
            "revision": sha,
            "file_patterns": patterns,
            "n_files_requested": n,
            "n_files_listed": len(files),
        }
    )


def _row_turns(row: dict, field_name: str) -> list[dict]:
    turns = row[field_name]
    if isinstance(turns, str):
        turns = json.loads(turns)
    if not isinstance(turns, list):
        raise ValueError(f"column {field_name!r} is {type(turns).__name__}, not a list of turns")
    return turns


def convert_tool_messages(
    entry: dict,
    *,
    n: int | None,
    out_dir: Path,
    opts: agent_traces.RenderOptions,
    heldout_frac: float,
    rows_fn: Callable[..., Iterable[dict]] | None = None,
) -> Path:
    """One Hub row's chat-turn trajectory → one messages row; ``n`` counts rows written.

    ``train.convert``: ``column`` (turn list, default ``messages``; a JSON string is decoded),
    ``keep_if`` (``{column: value}``, every one must equal), ``tools_column`` (tool schemas added
    to the system prompt), ``id_column`` (held-out hash key; default the first turns' text),
    ``model_column`` / ``category_column`` (index fields), ``exclude_overlap``.
    """
    train = entry["train"]
    spec = _convert_spec(entry)
    column = str(spec.get("column") or "messages")
    keep_if = dict(spec.get("keep_if") or {})
    overlap = benchmark_index(spec["exclude_overlap"]) if spec.get("exclude_overlap") else None
    rows = (rows_fn or iter_rows)(
        train["hf_path"],
        split=train.get("split") or "train",
        subset=train.get("subset"),
        revision=train.get("revision"),
        data_files=train.get("data_files"),
    )
    with _TraceSplitWriter(
        entry["id"], out_dir, opts=opts, heldout_frac=heldout_frac, overlap=overlap
    ) as writer:
        for i, row in enumerate(rows):
            if n is not None and writer.written >= n:
                break
            if any(row.get(key) != value for key, value in keep_if.items()):
                writer.skip("skipped_filter")
                continue
            try:
                turns = _row_turns(row, column)
                tools = row.get(spec["tools_column"]) if spec.get("tools_column") else None
                if isinstance(tools, str):
                    tools = json.loads(tools)
                messages, stats = agent_traces.chat_to_messages(turns, opts, tools=tools)
            except Exception as exc:  # noqa: BLE001
                print(f"skip row {i}: {exc}", file=sys.stderr)
                writer.skip("skipped_error")
                continue
            if spec.get("model_column") and row.get(spec["model_column"]):
                stats.teacher_models.add(str(row[spec["model_column"]]))
            if spec.get("id_column"):
                source_id = str(row[spec["id_column"]])
            else:
                head = json.dumps(turns[:3], ensure_ascii=False, sort_keys=True, default=str)
                source_id = hashlib.sha256(head.encode()).hexdigest()[:16]
            category = str(row.get(spec["category_column"])) if spec.get("category_column") else None
            writer.write(source_id, category, messages, stats)
    return writer.write_meta(
        {
            "hf_path": train["hf_path"],
            "revision": train.get("revision"),
            "split": train.get("split") or "train",
            "subset": train.get("subset"),
            "data_files": train.get("data_files"),
            "column": column,
            "keep_if": keep_if,
            "n_requested": n,
        }
    )


def _convert_spec(entry: dict) -> dict:
    return dict((entry.get("train") or {}).get("convert") or {})


def _seed_id(question: str, *, prefix: str) -> str:
    return f"{prefix}-" + hashlib.sha256(question.encode()).hexdigest()[:10]


def _as_messages(user: str, assistant: str, *, system: str | None = None) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if system and system.strip():
        messages.append({"role": "system", "content": system.strip()})
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": assistant})
    return {"messages": messages}


def _parse_score(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def convert_harbor(
    entry: dict,
    *,
    n: int | None,
    out_dir: Path,
    with_solution: bool = False,
    stream_rows_fn: Callable[..., list[dict]] | None = None,
    instruction_reader: Callable[[str], str | None] | None = None,
    solution_reader: Callable[[str], str | None] | None = None,
) -> Path:
    """Write instruction-only seeds; optionally a separate solution messages JSONL."""
    entry_id = entry["id"]
    train = entry.get("train") or {}
    spec = _convert_spec(entry)
    prepare_mod.require_publishable_license(entry_id, entry.get("license"))
    hf_path = train["hf_path"]
    revision = train.get("revision") or entry.get("revision")
    split = train.get("split") or "train"
    question_from = str(spec.get("question_from") or "").strip() or None
    row_license_field = str(spec.get("row_license_field") or "").strip() or None
    question_field = str(spec.get("question_field") or "instruction")
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds_path = out_dir / f"{entry_id}.seeds.jsonl"
    solution_path = out_dir / f"{entry_id}.solution.messages.jsonl"

    stream = stream_rows_fn or stream_rows
    # Cap streaming only when n is set; holdouts are dropped after the stream.
    rows = stream(hf_path, split=split, subset=train.get("subset"), n=None, revision=revision)
    if instruction_reader is None and question_from == harbor_mod.HARBOR_BUNDLE:
        instruction_reader = harbor_mod.build_harbor_bundle_reader(
            hf_path, revision, log=lambda msg: print(msg, file=sys.stderr)
        )
    if with_solution and solution_reader is None:
        solution_reader = harbor_mod.build_harbor_bundle_reader(
            hf_path, revision, log=lambda msg: print(msg, file=sys.stderr), read_solution=True
        )

    counts = {
        "written": 0,
        "excluded": 0,
        "skipped_empty": 0,
        "skipped_license": 0,
        "skipped_no_archive": 0,
        "skipped_solution": 0,
        "solution_written": 0,
    }
    prefix = entry_id.split("_", 1)[0][:4]
    sol_cm = solution_path.open("w", encoding="utf-8") if with_solution else contextlib.nullcontext()
    with seeds_path.open("w", encoding="utf-8") as f_seeds, sol_cm as f_sol:
        for row in rows:
            if harbor_mod.row_excluded_from_train(row):
                counts["excluded"] += 1
                continue
            task_id = str(row.get("task_id") or "").strip()
            if question_from == harbor_mod.HARBOR_BUNDLE:
                question = (instruction_reader(task_id) or "").strip() if instruction_reader else ""
                if not question:
                    counts["skipped_no_archive"] += 1
                    continue
            else:
                question = str(row.get(question_field) or "").strip()
                if not question:
                    counts["skipped_empty"] += 1
                    continue
            license_label = entry.get("license")
            if row_license_field:
                row_license = str(row.get(row_license_field) or "").strip()
                if row_license:
                    license_label = row_license
            try:
                license_label = prepare_mod.require_publishable_license(entry_id, license_label)
            except ValueError:
                counts["skipped_license"] += 1
                continue
            seed = {
                "id": _seed_id(question, prefix=prefix),
                "question": question,
                "gold": "",
                "task_id": task_id or None,
                "pool": row.get("pool"),
                "license": license_label,
                "revision": revision,
                "source": {
                    "hub": hf_path,
                    "split": split,
                    "revision": revision,
                    "task_id": task_id or None,
                    "license": license_label,
                },
            }
            f_seeds.write(json.dumps(seed, ensure_ascii=False) + "\n")
            counts["written"] += 1
            if with_solution and f_sol is not None and solution_reader is not None and task_id:
                solution = (solution_reader(task_id) or "").strip()
                if not solution:
                    counts["skipped_solution"] += 1
                else:
                    f_sol.write(
                        json.dumps(_as_messages(question, solution), ensure_ascii=False) + "\n"
                    )
                    counts["solution_written"] += 1
            if n is not None and counts["written"] >= n:
                break

    meta = {
        "entry_id": entry_id,
        "hf_path": hf_path,
        "split": split,
        "revision": revision,
        "n_requested": n,
        "counts": counts,
        "output": str(seeds_path),
        "solution_output": str(solution_path) if with_solution else None,
        "halo_ready_note": (
            "Seeds are instruction-only. Run synth template --seeds on this file for judged "
            "assistant turns. The solution JSONL is not a Halo mix; do not set halo_dataset."
        ),
    }
    meta_path = out_dir / f"{entry_id}.seeds.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, sort_keys=True))
    return seeds_path


def _run_checker(checker: str, payload: Mapping[str, Any]) -> bool:
    argv = shlex.split(checker)
    if not argv:
        raise ValueError("--checker must be a non-empty command")
    proc = subprocess.run(
        argv,
        input=json.dumps(payload, ensure_ascii=False),
        text=True,
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def convert_preference_pairs(
    entry: dict,
    *,
    n: int | None,
    out_dir: Path,
    checker: str | None,
    stream_rows_fn: Callable[..., list[dict]] | None = None,
) -> Path:
    """Write Halo DPO rows after a checker keeps the pair. Separate from synth DPO exports."""
    entry_id = entry["id"]
    train = entry.get("train") or {}
    spec = _convert_spec(entry)
    if not checker:
        raise ValueError(
            f"{entry_id}: preference convert requires --checker <command> "
            "(reads one pair JSON on stdin; exit 0 to keep)"
        )
    prepare_mod.require_publishable_license(entry_id, entry.get("license"))
    prompt_col = str(spec.get("prompt") or "question")
    chosen_col = str(spec.get("chosen") or "chosen")
    rejected_col = str(spec.get("rejected") or "rejected")
    system_col = str(spec.get("system") or "").strip() or None
    hf_path = train["hf_path"]
    revision = train.get("revision") or entry.get("revision")
    split = train.get("split") or "train"
    stream = stream_rows_fn or stream_rows
    rows = stream(hf_path, split=split, subset=train.get("subset"), n=n, revision=revision)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{entry_id}.dpo.jsonl"
    counts = {"written": 0, "skipped_empty": 0, "skipped_identical": 0, "checker_rejected": 0}
    with out_path.open("w", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            prompt = str(row.get(prompt_col) or "").strip()
            chosen = str(row.get(chosen_col) or "").strip()
            rejected = str(row.get(rejected_col) or "").strip()
            system = str(row.get(system_col) or "").strip() if system_col else ""
            if not prompt or not chosen or not rejected:
                counts["skipped_empty"] += 1
                continue
            if chosen == rejected:
                counts["skipped_identical"] += 1
                continue
            payload = {
                "id": str(row.get("id") or f"{entry_id}-{i}"),
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "system": system,
                "lang": row.get("lang"),
                "vulnerability": row.get("vulnerability"),
            }
            if not _run_checker(checker, payload):
                counts["checker_rejected"] += 1
                continue
            prompt_msgs: list[dict[str, str]] = []
            if system:
                prompt_msgs.append({"role": "system", "content": system})
            prompt_msgs.append({"role": "user", "content": prompt})
            dpo_row = {
                "id": payload["id"],
                "prompt": prompt_msgs,
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
            }
            fh.write(json.dumps(dpo_row, ensure_ascii=False) + "\n")
            counts["written"] += 1
    meta = {
        "entry_id": entry_id,
        "hf_path": hf_path,
        "split": split,
        "revision": revision,
        "columns": {
            "prompt": prompt_col,
            "chosen": chosen_col,
            "rejected": rejected_col,
            "system": system_col,
        },
        "n_requested": n,
        "counts": counts,
        "output": str(out_path),
        "halo_ready_note": (
            "DPO JSONL is separate from datasets/out/synth/<domain>/dpo.jsonl. "
            "Do not set halo_dataset until a reviewed checker keep is wired."
        ),
    }
    meta_path = out_dir / f"{entry_id}.dpo.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, sort_keys=True))
    return out_path


def convert_score_slice(
    entry: dict,
    *,
    n: int | None,
    out_dir: Path,
    stream_rows_fn: Callable[..., list[dict]] | None = None,
) -> Path:
    """Keep a high-score slice of an input/output Hub set as messages. Refuses a full dump."""
    entry_id = entry["id"]
    train = entry.get("train") or {}
    spec = _convert_spec(entry)
    prepare_mod.require_publishable_license(entry_id, entry.get("license"))
    if n is None:
        raise ValueError(
            f"{entry_id}: refuse full dump; pass -n <cap> (at most {DEFAULT_SCORE_SLICE_CAP})"
        )
    if n > DEFAULT_SCORE_SLICE_CAP:
        raise ValueError(
            f"{entry_id}: -n {n} exceeds score-slice cap {DEFAULT_SCORE_SLICE_CAP}"
        )
    user_col = str(spec.get("user") or "input")
    assistant_col = str(spec.get("assistant") or "output")
    score_field = str(spec.get("score_field") or "average_test_score")
    min_score = float(spec.get("min_score") if spec.get("min_score") is not None else 1.0)
    status_field = str(spec.get("status_field") or "").strip() or None
    status_ok = str(spec.get("status_ok") or "").strip() or None
    hf_path = train["hf_path"]
    revision = train.get("revision") or entry.get("revision")
    split = train.get("split") or "train"
    stream = stream_rows_fn or stream_rows
    # Stream more than n so score filtering can still fill the cap.
    scan = max(n * 20, n)
    rows = stream(hf_path, split=split, subset=train.get("subset"), n=scan, revision=revision)
    if rows:
        missing = {score_field, user_col, assistant_col} - set(rows[0].keys())
        if missing:
            raise ValueError(
                f"{entry_id}: pinned rows lack columns {sorted(missing)}; "
                f"have {sorted(rows[0].keys())}"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{entry_id}.messages.jsonl"
    counts = {"written": 0, "scanned": 0, "skipped_score": 0, "skipped_empty": 0, "skipped_status": 0}
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            counts["scanned"] += 1
            user = str(row.get(user_col) or "").strip()
            assistant = str(row.get(assistant_col) or "").strip()
            if not user or not assistant:
                counts["skipped_empty"] += 1
                continue
            if status_field and status_ok is not None:
                if str(row.get(status_field) or "").strip() != status_ok:
                    counts["skipped_status"] += 1
                    continue
            score = _parse_score(row.get(score_field))
            if score is None or score < min_score:
                counts["skipped_score"] += 1
                continue
            fh.write(json.dumps(_as_messages(user, assistant), ensure_ascii=False) + "\n")
            counts["written"] += 1
            if counts["written"] >= n:
                break
    meta = {
        "entry_id": entry_id,
        "hf_path": hf_path,
        "split": split,
        "revision": revision,
        "score_field": score_field,
        "min_score": min_score,
        "status_field": status_field,
        "status_ok": status_ok,
        "columns": {"user": user_col, "assistant": assistant_col},
        "n_requested": n,
        "counts": counts,
        "output": str(out_path),
        "halo_ready_note": (
            "High-score slice only. Validate before flipping halo_ready; never train the raw 5M."
        ),
    }
    meta_path = out_dir / f"{entry_id}.messages.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, sort_keys=True))
    return out_path


def check_full_messages(entry_id: str, out_dir: Path) -> None:
    """Refuse a partial or stale local conversion before a Modal launch."""
    train = entry_by_id(load_catalog(), entry_id)["train"]
    path = out_dir / f"{entry_id}.messages.jsonl"
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    expected = {
        "entry_id": entry_id, "hf_path": train["hf_path"], "revision": train.get("revision"),
        "split": train.get("split") or "train", "subset": train.get("subset"), "n_requested": None,
    }
    if any(key not in meta or meta[key] != value for key, value in expected.items()):
        raise ValueError(f"{path} is a partial conversion or its source changed")
    with path.open("rb") as rows:
        count = sum(1 for _ in rows)
    if not count or count != meta.get("n_written"):
        raise ValueError(f"{path} has {count} rows, expected {meta.get('n_written')}")


def convert_entry(
    entry_id: str,
    *,
    n: int | None,
    out_dir: Path,
    opts: "agent_traces.RenderOptions | None" = None,
    heldout_frac: float = 0.05,
    with_solution: bool = False,
    checker: str | None = None,
    stream_rows_fn: Callable[..., list[dict]] | None = None,
    instruction_reader: Callable[[str], str | None] | None = None,
    solution_reader: Callable[[str], str | None] | None = None,
) -> Path:
    catalog = load_catalog()
    entry = entry_by_id(catalog, entry_id)
    train = entry.get("train") or {}
    if not train.get("hf_path"):
        raise ValueError(f"{entry_id} has no train.hf_path")
    policy = str(train.get("train_policy") or "")
    if policy == REVIEW_REQUIRED:
        raise ValueError(
            f"{entry_id}: train_policy is {REVIEW_REQUIRED!r}; refuse convert until reviewed"
        )
    if train.get("format") == catalog_lib.TRACE_EVENTS_FORMAT:
        return convert_agent_traces(
            entry,
            n=n,
            out_dir=out_dir,
            opts=opts or agent_traces.RenderOptions(),
            heldout_frac=heldout_frac,
        )
    if train.get("format") == catalog_lib.TRACE_MESSAGES_FORMAT:
        return convert_tool_messages(
            entry,
            n=n,
            out_dir=out_dir,
            opts=opts or agent_traces.RenderOptions(),
            heldout_frac=heldout_frac,
        )
    spec = _convert_spec(entry)
    kind = str(spec.get("kind") or "").strip()
    fmt = str(train.get("format") or "").strip()
    if kind == "finance_filings_split":
        from posttrain.datasets import finance_filings  # noqa: PLC0415

        report = finance_filings.build(
            train_path=out_dir / f"{entry_id}.messages.jsonl",
            eval_path=finance_filings.HUB_EVAL,
            report_path=out_dir / "finance_filings.heldout.json",
            min_eval_rows=int(spec.get("min_eval_rows") or finance_filings.MIN_EVAL_ROWS),
            limit=n,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return Path(report["train_path"])
    if kind == "harbor" or fmt == "harbor":
        return convert_harbor(
            entry,
            n=n,
            out_dir=out_dir,
            with_solution=with_solution,
            stream_rows_fn=stream_rows_fn,
            instruction_reader=instruction_reader,
            solution_reader=solution_reader,
        )
    if kind == "preference_pairs" or fmt == "preference_pairs":
        return convert_preference_pairs(
            entry,
            n=n,
            out_dir=out_dir,
            checker=checker,
            stream_rows_fn=stream_rows_fn,
        )
    if kind == "score_slice":
        return convert_score_slice(
            entry, n=n, out_dir=out_dir, stream_rows_fn=stream_rows_fn
        )
    if entry.get("halo_ready"):
        print(
            f"note: {entry_id} is already halo_ready; conversion is still useful for local mixes",
            file=sys.stderr,
        )
    converter = detect_converter(entry)
    stream_kwargs: dict[str, Any] = {}
    if train.get("json_columns"):
        stream_kwargs["json_columns"] = list(train["json_columns"])
    rows = (stream_rows_fn or stream_rows)(
        train["hf_path"],
        split=train.get("split") or "train",
        subset=train.get("subset"),
        n=n,
        revision=train.get("revision"),
        **stream_kwargs,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{entry_id}.messages.jsonl"
    exclude = spec.get("exclude_overlap") or []
    index = benchmark_index(exclude)
    written = 0
    skipped = 0
    overlapping = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            try:
                msg = converter(row)
            except Exception:  # noqa: BLE001
                skipped += 1
                continue
            messages = msg.get("messages") or []
            if (
                len(messages) < 2
                or not messages[0].get("content")
                or not messages[-1].get("content")
            ):
                skipped += 1
                continue
            if exclude and index.match(contamination.row_text(msg)):
                overlapping += 1
                continue
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")
            written += 1
    meta = {
        "entry_id": entry_id,
        "hf_path": train["hf_path"],
        "split": train.get("split") or "train",
        "subset": train.get("subset"),
        "revision": train.get("revision"),
        "n_requested": n,
        "n_written": written,
        "n_skipped": skipped,
        "n_dropped_overlap": overlapping,
        "output": str(out_path),
        "halo_ready_note": (
            "Set catalog halo_ready: true only after "
            f"`validate.py` PASSes on this file (absolute path or Hub push)."
        ),
    }
    meta_path = out_dir / f"{entry_id}.messages.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, sort_keys=True))
    print(
        "\nNext: point a Halo YAML dataset: at an absolute path or Hub push of this JSONL, "
        "then run validate.py. Only then flip halo_ready in catalogs/<domain>/.",
        file=sys.stderr,
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entry", required=True, help="catalog entry id to convert")
    p.add_argument("--check-full-messages", action="store_true", help="check an existing full messages export")
    p.add_argument("-n", type=int, default=200, help="max rows (default 200; 0 = all streamed)")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument(
        "--with-solution",
        action="store_true",
        help="Harbor only: also write <entry>.solution.messages.jsonl (not a Halo mix)",
    )
    p.add_argument(
        "--checker",
        default=None,
        help="preference_pairs only: shell command; stdin JSON pair, exit 0 to keep",
    )
    agent = p.add_argument_group("agent traces (train.format: claude_code_events / tool_messages)")
    agent.add_argument("--drop-thinking", action="store_true", help="omit <think> blocks")
    agent.add_argument(
        "--max-tool-result-chars", type=int, default=2000,
        help="truncate each tool result to this many chars, head+tail (0 = keep all)",
    )
    agent.add_argument(
        "--max-total-chars", type=int, default=0,
        help="skip sessions longer than this after rendering (0 = no limit)",
    )
    agent.add_argument(
        "--heldout-frac", type=float, default=0.05,
        help="fraction of sessions hashed into the held-out JSONL (default 0.05)",
    )
    args = p.parse_args(argv)
    n = None if args.n == 0 else args.n
    opts = agent_traces.RenderOptions(
        keep_thinking=not args.drop_thinking,
        max_tool_result_chars=args.max_tool_result_chars,
        max_total_chars=args.max_total_chars,
    )
    try:
        if args.check_full_messages:
            check_full_messages(args.entry, args.out_dir)
            return 0
        convert_entry(
            args.entry,
            n=n,
            out_dir=args.out_dir,
            opts=opts,
            heldout_frac=args.heldout_frac,
            with_solution=args.with_solution,
            checker=args.checker,
        )
    except KeyError as exc:
        print(f"unknown entry: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"convert failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    import os

    code = main()
    # datasets/pyarrow can abort during interpreter finalization after a clean write.
    os._exit(code)
