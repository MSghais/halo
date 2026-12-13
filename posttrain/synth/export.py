"""Build Halo method exports from a synth sidecar (DPO, offline GRPO, prompts, traces)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from posttrain.datasets.fr_regulated.build_examples import make_messages
from posttrain.synth.check import (
    check_template_answer,
    extract_final,
    gold_answer,
    is_checkable_answer,
    normalize_answer,
)
from posttrain.synth.log import log
from posttrain.synth.writer import OUT_ROOT

EXPORT_NAMES = ("dpo", "grpo_offline", "kto", "prompts", "traces", "teacher_compare", "enriched")

# Catalog cyber's sidecar is unverifiable. Checked preference rows live in these folders.
CYBER_PREFERENCE_DOMAINS = ("cyber_cve", "cyber_controls", "cyber_advisory", "cyber_attack")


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
    assistant, gold = str(attempt.get("assistant") or ""), str(attempt.get("gold") or "")
    return str(check_template_answer(assistant, gold)["verdict"])


MAX_LENGTH_RATIO = 1.5


def _student_rollouts(attempts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Collect program-checked student rollouts from any attempt that scored pass@k."""
    for attempt in attempts:
        check = attempt.get("check") if isinstance(attempt.get("check"), dict) else {}
        student = check.get("student") if isinstance(check.get("student"), dict) else {}
        rollouts = student.get("rollouts")
        if isinstance(rollouts, list) and rollouts:
            checked = [dict(r) for r in rollouts if isinstance(r, Mapping)]
            if check.get("method") == "final_answer":
                for rollout in checked:
                    result = check_template_answer(str(rollout.get("text") or ""), str(attempt.get("gold") or ""))
                    rollout["verdict"] = result["verdict"]
            return checked
    return []


def _length_matched_pair(
    rollouts: Sequence[Mapping[str, Any]],
) -> tuple[str, str, float] | None:
    """Shortest program match paired with the closest-length mismatch, or None."""
    matches = [
        r
        for r in rollouts
        if str(r.get("verdict") or "") == "match" and str(r.get("text") or "").strip()
    ]
    mismatches = [
        r
        for r in rollouts
        if str(r.get("verdict") or "") == "mismatch" and str(r.get("text") or "").strip()
    ]
    if not matches or not mismatches:
        return None
    chosen = min(matches, key=lambda r: int(r.get("length") or len(str(r.get("text") or ""))))
    chosen_text = str(chosen.get("text") or "")
    chosen_len = max(1, int(chosen.get("length") or len(chosen_text)))
    rejected = min(
        mismatches,
        key=lambda r: abs(int(r.get("length") or len(str(r.get("text") or ""))) - chosen_len),
    )
    reject_text = str(rejected.get("text") or "")
    reject_len = max(1, int(rejected.get("length") or len(reject_text)))
    longer = max(chosen_len, reject_len)
    shorter = min(chosen_len, reject_len)
    ratio = longer / shorter
    if ratio > MAX_LENGTH_RATIO:
        return None
    return chosen_text, reject_text, ratio


def build_dpo_rows(sidecar: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One preference pair per id from length-matched student match/mismatch rollouts.

    Teacher sidecar attempts never become DPO rows. Groups without student rollouts
    (no ``--score-student`` / ``synth.filter``) export nothing.
    """
    rows: list[dict[str, Any]] = []
    for rid, attempts in group_by_id(sidecar).items():
        rollouts = _student_rollouts(attempts)
        pair = _length_matched_pair(rollouts)
        if pair is None:
            continue
        chosen_text, reject_text, length_ratio = pair
        head = next((a for a in attempts if a.get("kept")), attempts[0])
        row = {
            "id": rid,
            "prompt": _user_prompt(head),
            "chosen": _assistant_turn(chosen_text),
            "rejected": _assistant_turn(reject_text),
            "length_ratio": length_ratio,
        }
        row.update(_meta_from_side(head))
        rows.append(row)
    return rows


def _binary_label(attempt: Mapping[str, Any], verdict: str | None) -> bool:
    """Program reward for one attempt: same rule as offline GRPO, as a bool."""
    check = attempt.get("check") or {}
    if verdict is None:
        return bool(attempt.get("kept")) or bool(check.get("ok"))
    return verdict == "match" and check.get("ok") is True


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
            rewards.append(1.0 if _binary_label(attempt, verdict) else 0.0)
        # Size-1 groups have no GRPO learning signal.
        if len(completions) < 2:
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


def build_kto_rows(sidecar: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """KTO: one unpaired {prompt, completion, label} per non-empty checked completion.

    Uses the same program verdicts as offline GRPO and skips unverifiable ids. Size-1
    groups are kept (KTO does not need a contrast pair).
    """
    rows: list[dict[str, Any]] = []
    for rid, attempts in group_by_id(sidecar).items():
        attempts = sorted(attempts, key=lambda a: int(a.get("sample") or 0))
        verdicts = [_answer_verdict(a) for a in attempts]
        if not attempts or "unverifiable" in verdicts:
            continue
        for attempt, verdict in zip(attempts, verdicts, strict=True):
            text = str(attempt.get("assistant") or "")
            if not text.strip():
                continue
            row = {
                "id": rid,
                "prompt": _user_prompt(attempt),
                "completion": _assistant_turn(text),
                "label": _binary_label(attempt, verdict),
            }
            row.update(_meta_from_side(attempt))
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
            "answer": gold_answer(str(gold)),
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


def _side_get(side: Mapping[str, Any], key: str) -> Any:
    if side.get(key) not in (None, ""):
        return side[key]
    meta = side.get("meta") if isinstance(side.get("meta"), dict) else {}
    if meta.get(key) not in (None, ""):
        return meta[key]
    return None


def _derive_tags(side: Mapping[str, Any], *, difficulty_student: str | None) -> list[str]:
    tags: list[str] = []
    for key in ("domain", "topic", "answer_type"):
        value = _side_get(side, key)
        if value not in (None, ""):
            tags.append(str(value))
    if difficulty_student not in (None, ""):
        tags.append(f"student_{difficulty_student}")
    else:
        seed = _side_get(side, "difficulty_seed") or _side_get(side, "difficulty")
        if seed not in (None, ""):
            tags.append(f"seed_{seed}")
    # Dedupe, preserve order.
    seen: set[str] = set()
    out: list[str] = []
    for tag in tags:
        if tag not in seen:
            seen.add(tag)
            out.append(tag)
    return out


def build_enriched_rows(
    train: Sequence[Mapping[str, Any]],
    sidecar: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Kept SFT rows with flat analysis columns (gold, difficulties, judge, tags, …)."""
    by_id = group_by_id(sidecar)
    rows: list[dict[str, Any]] = []
    for train_row in train:
        rid = str(train_row.get("id") or "")
        if not rid:
            continue
        messages = train_row.get("messages")
        if not isinstance(messages, list) or not messages:
            continue
        attempts = by_id.get(rid) or []
        kept = next(
            (a for a in sorted(attempts, key=lambda x: int(x.get("sample") or 0)) if a.get("kept")),
            None,
        )
        if kept is None and attempts:
            kept = attempts[0]
        if kept is None:
            # Train row without sidecar — still emit slim + empty analysis fields.
            rows.append(
                {
                    "id": rid,
                    "messages": messages,
                    "gold": "",
                    "question": "",
                    "topic": "",
                    "difficulty_seed": "",
                    "difficulty_student": "",
                    "student_pass_rate": None,
                    "answer_type": "",
                    "task_type": "",
                    "language": "",
                    "hinted": False,
                    "teacher_name": "",
                    "judge_verdict": "",
                    "controller_revised": False,
                    "tags": [],
                    "source_hub": "",
                    "source_license": "",
                }
            )
            continue
        check = kept.get("check") if isinstance(kept.get("check"), dict) else {}
        student = check.get("student") if isinstance(check.get("student"), dict) else {}
        judge = check.get("judge") if isinstance(check.get("judge"), dict) else {}
        teachers = kept.get("teachers") if isinstance(kept.get("teachers"), dict) else {}
        reasoning = teachers.get("reasoning") if isinstance(teachers.get("reasoning"), dict) else {}
        controller = kept.get("controller") if isinstance(kept.get("controller"), dict) else {}
        source = kept.get("source") if isinstance(kept.get("source"), dict) else {}
        difficulty_seed = (
            _side_get(kept, "difficulty_seed")
            or _side_get(kept, "difficulty")
            or ""
        )
        difficulty_student = (
            _side_get(kept, "difficulty_student")
            or student.get("difficulty")
            or ""
        )
        pass_rate = kept.get("student_pass_rate")
        if pass_rate is None:
            pass_rate = student.get("pass_rate")
        gold = kept.get("gold")
        if gold is None or str(gold).strip() == "":
            gold = kept.get("support_span") or ""
        question = str(kept.get("question") or "")
        if not question and messages and isinstance(messages[0], dict):
            question = str(messages[0].get("content") or "")
        row = {
            "id": rid,
            "messages": messages,
            "gold": str(gold),
            "question": question,
            "topic": str(_side_get(kept, "topic") or ""),
            "difficulty_seed": str(difficulty_seed or ""),
            "difficulty_student": str(difficulty_student or ""),
            "student_pass_rate": float(pass_rate) if pass_rate is not None else None,
            "answer_type": str(_side_get(kept, "answer_type") or ""),
            "task_type": str(_side_get(kept, "task_type") or ""),
            "language": str(_side_get(kept, "language") or ""),
            "hinted": bool(kept.get("hinted")),
            "teacher_name": str(reasoning.get("name") or teachers.get("name") or ""),
            "judge_verdict": str(judge.get("verdict") or ""),
            "controller_revised": bool(controller.get("revised")),
            "tags": _derive_tags(kept, difficulty_student=str(difficulty_student or "") or None),
            "source_hub": str(source.get("hub") or source.get("dataset") or ""),
            "source_license": str(source.get("license") or ""),
        }
        rows.append(row)
    return rows


def _teacher_stats(attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    checks = [a.get("check") or {} for a in attempts]
    scores = [c["judge"]["score"] for c in checks if isinstance((c.get("judge") or {}).get("score"), int)]
    return {
        "attempts": len(attempts),
        "gold_match": sum(1 for c in checks if c.get("verdict") == "match"),
        "judge_supported": sum(1 for c in checks if (c.get("judge") or {}).get("ok") is True),
        "kept": sum(1 for a in attempts if a.get("kept")),
        "mean_judge_score": round(sum(scores) / len(scores), 3) if scores else None,
    }


def build_teacher_compare_rows(sidecar: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per fan-out seed: per-teacher gold matches, judge verdicts and scores, each
    attempt's Final: answer, and whether every teacher's attempts reached the same answer."""
    rows: list[dict[str, Any]] = []
    for rid, attempts in group_by_id(a for a in sidecar if a.get("teacher")).items():
        by_teacher: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for attempt in sorted(attempts, key=lambda a: int(a.get("sample") or 0)):
            by_teacher[str(attempt["teacher"])].append(attempt)
        teachers = {}
        for name, mine in by_teacher.items():
            teachers[name] = {
                **_teacher_stats(mine),
                "finals": [extract_final(str(a.get("assistant") or "")) for a in mine],
                "judge_scores": [((a.get("check") or {}).get("judge") or {}).get("score") for a in mine],
            }
        finals = {normalize_answer(f) for t in teachers.values() for f in t["finals"] if f}
        head = attempts[0]
        row = {
            "id": rid,
            "question": head.get("question") or "",
            "gold": head.get("gold"),
            "teachers": teachers,
            "agreement": len(finals) == 1 and all(None not in t["finals"] for t in teachers.values()),
        }
        row.update(_meta_from_side(head))
        rows.append(row)
    return rows


def summarize_teachers(sidecar: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-teacher totals over every fan-out attempt in ``sidecar``."""
    by_teacher: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for attempt in sidecar:
        if attempt.get("teacher"):
            by_teacher[str(attempt["teacher"])].append(attempt)
    return {name: _teacher_stats(attempts) for name, attempts in sorted(by_teacher.items())}


def write_exports(
    out_dir: Path,
    *,
    sidecar_path: Path | None = None,
    sidecar_rows: Sequence[Mapping[str, Any]] | None = None,
    train_path: Path | None = None,
    train_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write method JSONL files next to train/sidecar. Returns per-export counts and paths."""
    rows = list(sidecar_rows) if sidecar_rows is not None else read_jsonl(
        sidecar_path or (out_dir / "sidecar.jsonl")
    )
    blocked = {
        str(row.get("id") or "") for row in rows
        if (row.get("check") or {}).get("decontam", {}).get("ok") is False
        or (row.get("check") or {}).get("student", {}).get("keep_band") is False
        or (row.get("check") or {}).get("detail") == "source_gold_conflict"
    }
    rows = [row for row in rows if str(row.get("id") or "") not in blocked]
    train = (
        list(train_rows)
        if train_rows is not None
        else read_jsonl(train_path or (out_dir / "train.jsonl"))
    )
    train = [row for row in train if str(row.get("id") or "") not in blocked]
    builders = {
        "dpo": build_dpo_rows,
        "grpo_offline": build_grpo_offline_rows,
        "kto": build_kto_rows,
        "prompts": build_prompts_rows,
        "traces": build_traces_rows,
        "teacher_compare": build_teacher_compare_rows,
    }
    summary: dict[str, Any] = {"exports": {}}
    for name, build in builders.items():
        built = build(rows)
        path = out_dir / f"{name}.jsonl"
        n = write_jsonl(path, built)
        summary["exports"][name] = {"path": str(path), "rows": n}
        if name == "kto":
            n_true = sum(1 for row in built if row.get("label") is True)
            n_false = n - n_true
            summary["exports"][name]["n_true"] = n_true
            summary["exports"][name]["n_false"] = n_false
            log(f"export kto: {n} rows (true={n_true} false={n_false}) → {path}")
        elif name == "teacher_compare":
            totals = summarize_teachers(rows)
            summary["exports"][name]["teachers"] = totals
            log(f"export teacher_compare: {n} seeds → {path}; teachers={totals}")
        else:
            log(f"export {name}: {n} rows → {path}")
    enriched = build_enriched_rows(train, rows)
    enriched_path = out_dir / "enriched.jsonl"
    n_enriched = write_jsonl(enriched_path, enriched)
    summary["exports"]["enriched"] = {"path": str(enriched_path), "rows": n_enriched}
    log(f"export enriched: {n_enriched} rows → {enriched_path}")
    return summary


def export_cyber_preferences(root: Path) -> dict[str, Any]:
    """Write synth/cyber kto and offline-GRPO JSONL from the cyber_* sidecars.

    One writer for those paths. Per-folder counts are logged. Other cyber exports
    (SFT train, enriched) are left as they are.
    """
    combined: list[dict[str, Any]] = []
    folders: dict[str, dict[str, int]] = {}
    for name in CYBER_PREFERENCE_DOMAINS:
        side_path = root / name / "sidecar.jsonl"
        side = read_jsonl(side_path)
        if not side:
            raise FileNotFoundError(f"missing sidecar for {name}: {side_path}")
        kto = build_kto_rows(side)
        grpo = build_grpo_offline_rows(side)
        n_true = sum(1 for row in kto if row.get("label") is True)
        n_false = len(kto) - n_true
        folders[name] = {"kto_true": n_true, "kto_false": n_false, "grpo_groups": len(grpo)}
        log(
            f"cyber {name}: kto true={n_true} false={n_false} grpo_groups={len(grpo)}"
        )
        combined.extend(side)
    out_dir = root / "cyber"
    kto_rows = build_kto_rows(combined)
    grpo_rows = build_grpo_offline_rows(combined)
    n_kto = write_jsonl(out_dir / "kto.jsonl", kto_rows)
    n_grpo = write_jsonl(out_dir / "grpo_offline.jsonl", grpo_rows)
    n_true = sum(1 for row in kto_rows if row.get("label") is True)
    n_false = n_kto - n_true
    log(f"export cyber kto: {n_kto} rows (true={n_true} false={n_false}) → {out_dir / 'kto.jsonl'}")
    log(f"export cyber grpo_offline: {n_grpo} rows → {out_dir / 'grpo_offline.jsonl'}")
    return {
        "folders": folders,
        "exports": {
            "kto": {"rows": n_kto, "n_true": n_true, "n_false": n_false},
            "grpo_offline": {"rows": n_grpo},
        },
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Rebuild Halo method exports from a synth sidecar.")
    p.add_argument("--domain", required=True)
    p.add_argument("--out-root", type=Path, default=None)
    args = p.parse_args(argv)
    root = args.out_root or OUT_ROOT
    if args.domain == "cyber":
        summary = export_cyber_preferences(root)
    else:
        out_dir = root / args.domain
        summary = write_exports(out_dir, sidecar_path=out_dir / "sidecar.jsonl")
    sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
