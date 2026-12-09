"""Build Halo method exports from a synth sidecar (DPO, offline GRPO, prompts, traces)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from posttrain.datasets.fr_regulated.build_examples import make_messages
from posttrain.synth.check import check_template_answer, is_checkable_answer
from posttrain.synth.log import log

EXPORT_NAMES = ("dpo", "grpo_offline", "prompts", "traces")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def group_by_id(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rid = str(row.get("id") or "")
        if not rid:
            continue
        grouped[rid].append(dict(row))
    return dict(grouped)


def _user_prompt(side: Mapping[str, Any]) -> list[dict[str, str]]:
    """Student-facing user turn only (no teacher gold)."""
    question = (side.get("question") or "").strip()
    mode = side.get("mode") or ""
    if mode == "grounded":
        excerpt = side.get("excerpt") or ""
        persona = side.get("persona") or "agent"
        if excerpt and question:
            user = make_messages(excerpt, persona, question, "")[0]["content"]
            return [{"role": "user", "content": user}]
    if question:
        return [{"role": "user", "content": question}]
    messages = side.get("messages")
    if isinstance(messages, list) and messages:
        first = messages[0]
        if isinstance(first, dict) and first.get("role") == "user":
            return [{"role": "user", "content": str(first.get("content") or "")}]
    return [{"role": "user", "content": ""}]


def _assistant_turn(text: str) -> list[dict[str, str]]:
    return [{"role": "assistant", "content": text or ""}]


def _meta_from_side(side: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "domain",
        "mode",
        "topic",
        "difficulty",
        "answer_type",
        "language",
        "source",
        "teacher",
        "label_type",
    )
    out: dict[str, Any] = {}
    meta = side.get("meta") if isinstance(side.get("meta"), dict) else {}
    for key in keys:
        if key in side and side[key] not in (None, ""):
            out[key] = side[key]
        elif key in meta and meta[key] not in (None, ""):
            out[key] = meta[key]
    return out


def _answer_verdict(attempt: Mapping[str, Any]) -> str | None:
    """A template attempt's program verdict (match / mismatch / unverifiable), recomputed for
    sidecars written before verdicts were stored; None for attempts with no gold-answer check."""
    check = attempt.get("check") or {}
    if check.get("method") != "final_answer":
        return None
    if "verdict" in check:
        return str(check["verdict"])
    assistant, gold = str(attempt.get("assistant") or ""), str(attempt.get("gold") or "")
    return str(check_template_answer(assistant, gold)["verdict"])


def _reliably_rejected(attempt: Mapping[str, Any]) -> bool:
    """A rejected attempt is a safe DPO 'rejected' side only when a program or the judge said wrong."""
    verdict = _answer_verdict(attempt)
    detail = (attempt.get("check") or {}).get("detail")
    return verdict is None or verdict == "mismatch" or detail == "judge_rejected"


def build_dpo_rows(sidecar: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One preference pair per id that has a kept and a rejected sample."""
    rows: list[dict[str, Any]] = []
    for rid, attempts in group_by_id(sidecar).items():
        kept = [a for a in attempts if a.get("kept")]
        rejected = [a for a in attempts if not a.get("kept") and _reliably_rejected(a)]
        if not kept or not rejected:
            continue
        chosen_side = kept[0]
        reject_side = rejected[0]
        chosen_text = chosen_side.get("assistant") or ""
        reject_text = reject_side.get("assistant") or ""
        if not str(chosen_text).strip() or not str(reject_text).strip():
            continue
        row = {
            "id": rid,
            "prompt": _user_prompt(chosen_side),
            "chosen": _assistant_turn(str(chosen_text)),
            "rejected": _assistant_turn(str(reject_text)),
        }
        row.update(_meta_from_side(chosen_side))
        rows.append(row)
    return rows


def build_grpo_offline_rows(sidecar: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Offline GRPO: all samples for an id with binary rewards from the check gate."""
    rows: list[dict[str, Any]] = []
    for rid, attempts in group_by_id(sidecar).items():
        attempts = sorted(attempts, key=lambda a: int(a.get("sample") or 0))
        verdicts = [_answer_verdict(a) for a in attempts]
        if not attempts or "unverifiable" in verdicts:
            continue  # RL rewards must come from a program, not the judge
        completions: list[list[dict[str, str]]] = []
        rewards: list[float] = []
        for attempt, verdict in zip(attempts, verdicts, strict=True):
            text = str(attempt.get("assistant") or "")
            if not text.strip():
                continue
            completions.append(_assistant_turn(text))
            check = attempt.get("check") or {}
            if verdict is None:
                ok = bool(attempt.get("kept")) or bool(check.get("ok"))
            else:
                ok = verdict == "match" and check.get("detail") != "judge_rejected"
            rewards.append(1.0 if ok else 0.0)
        if len(completions) < 1:
            continue
        head = attempts[0]
        row = {
            "id": rid,
            "prompt": _user_prompt(head),
            "completions": completions,
            "rewards": rewards,
        }
        row.update(_meta_from_side(head))
        rows.append(row)
    return rows


def build_prompts_rows(sidecar: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Online RL / eval: one prompt + gold answer per id (gold never inside the prompt)."""
    rows: list[dict[str, Any]] = []
    for rid, attempts in group_by_id(sidecar).items():
        preferred = next((a for a in attempts if a.get("kept")), attempts[0])
        gold = preferred.get("gold")
        if _answer_verdict(preferred) is not None and not is_checkable_answer(str(gold or "")):
            continue  # no program can score answers against this gold
        if gold is None or str(gold).strip() == "":
            # Grounded answer rows: support span is the graded target.
            if preferred.get("label_type") == "answer":
                gold = preferred.get("support_span") or ""
            else:
                continue
        row = {
            "id": rid,
            "prompt": _user_prompt(preferred),
            "answer": str(gold),
        }
        row.update(_meta_from_side(preferred))
        rows.append(row)
    return rows


def build_traces_rows(sidecar: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Kept grounded (or any) rows that carry a ``trace`` list for writeups / agent evals."""
    rows: list[dict[str, Any]] = []
    for rid, attempts in group_by_id(sidecar).items():
        kept = next((a for a in attempts if a.get("kept") and a.get("trace")), None)
        if kept is None:
            continue
        question = kept.get("question") or ""
        assistant = kept.get("assistant") or ""
        messages = kept.get("messages")
        if not isinstance(messages, list):
            excerpt = kept.get("excerpt") or ""
            persona = kept.get("persona") or "agent"
            if excerpt and question:
                messages = make_messages(excerpt, persona, question, str(assistant))
            else:
                messages = [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": assistant},
                ]
        row = {
            "id": rid,
            "messages": messages,
            "trace": kept["trace"],
            "label_type": kept.get("label_type") or "",
        }
        row.update(_meta_from_side(kept))
        rows.append(row)
    return rows


def write_exports(
    out_dir: Path,
    *,
    sidecar_path: Path | None = None,
    sidecar_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write method JSONL files next to train/sidecar. Returns per-export counts and paths."""
    rows = list(sidecar_rows) if sidecar_rows is not None else read_jsonl(sidecar_path or (out_dir / "sidecar.jsonl"))
    builders = {
        "dpo": build_dpo_rows,
        "grpo_offline": build_grpo_offline_rows,
        "prompts": build_prompts_rows,
        "traces": build_traces_rows,
    }
    summary: dict[str, Any] = {"exports": {}}
    for name, build in builders.items():
        built = build(rows)
        path = out_dir / f"{name}.jsonl"
        n = write_jsonl(path, built)
        summary["exports"][name] = {"path": str(path), "rows": n}
        log(f"export {name}: {n} rows → {path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Rebuild Halo method exports from a synth sidecar.")
    p.add_argument("--domain", required=True)
    p.add_argument("--out-root", type=Path, default=None)
    args = p.parse_args(argv)
    from posttrain.synth.writer import OUT_ROOT

    root = args.out_root or OUT_ROOT
    out_dir = root / args.domain
    summary = write_exports(out_dir, sidecar_path=out_dir / "sidecar.jsonl")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
