"""Post-generate filter: decontam + student pass@k, then rewrite train/exports."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from posttrain.synth.config import apply_cli_overrides, load_config
from posttrain.synth.decontam import annotate_decontam, build_eval_corpus
from posttrain.synth.difficulty import annotate_pass_at_k, open_student
from posttrain.synth.export import group_by_id, read_jsonl, write_exports, write_jsonl
from posttrain.synth.log import log
from posttrain.synth.teachers import ClientFactory
from posttrain.synth.writer import OUT_ROOT


def _decontam_failed(row: Mapping[str, Any]) -> bool:
    deco = (row.get("check") or {}).get("decontam") or {}
    return not bool(deco.get("ok", True))


def _band_failed(row: Mapping[str, Any]) -> bool:
    st = (row.get("check") or {}).get("student") or {}
    if "keep_band" not in st:
        # Legacy / partial annotate: only drop when a band decision exists.
        return False
    return not bool(st.get("keep_band"))


def surviving_ids(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    """Ids that pass decontam and the pass@k band on every annotated attempt."""
    by_id = group_by_id(rows)
    keep: set[str] = set()
    for rid, attempts in by_id.items():
        if not attempts:
            continue
        if any(_decontam_failed(a) for a in attempts):
            continue
        if any(_band_failed(a) for a in attempts):
            continue
        # Need at least one teacher-kept attempt for SFT.
        if not any(a.get("kept") for a in attempts):
            continue
        keep.add(rid)
    return keep


def build_filtered_train(rows: Sequence[Mapping[str, Any]], keep_ids: set[str]) -> list[dict[str, Any]]:
    """First teacher-kept attempt per surviving id → SFT messages row."""
    train: list[dict[str, Any]] = []
    for rid, attempts in group_by_id(rows).items():
        if rid not in keep_ids:
            continue
        kept = next((a for a in sorted(attempts, key=lambda x: int(x.get("sample") or 0)) if a.get("kept")), None)
        if kept is None:
            continue
        question = str(kept.get("question") or "")
        assistant = str(kept.get("assistant") or "")
        train.append(
            {
                "id": rid,
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": assistant},
                ],
            }
        )
    return train


def filter_domain(
    *,
    domain: str,
    out_dir: Path,
    cfg,
    student_model: str,
    pass_k: int,
    drop_extremes: bool,
    n_limit: int | None = None,
    max_per_benchmark: int | None = None,
    skip_passk: bool = False,
    skip_decontam: bool = False,
    injected_corpus: Sequence[tuple[str, str]] | None = None,
    factory: ClientFactory | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Annotate sidecar, rewrite train + exports. Returns a JSON-serializable summary."""
    sidecar_path = out_dir / "sidecar.jsonl"
    train_path = out_dir / "train.jsonl"
    rows = read_jsonl(sidecar_path)
    if not rows:
        raise FileNotFoundError(f"no sidecar rows at {sidecar_path}")

    summary: dict[str, Any] = {
        "domain": domain,
        "n_in": len(rows),
        "n_ids": len(group_by_id(rows)),
    }

    if skip_decontam:
        annotated = [dict(r) for r in rows]
        for side in annotated:
            check = dict(side.get("check") or {})
            check["decontam"] = {"ok": True, "detail": "skipped", "benchmarks": []}
            side["check"] = check
        deco_stats = {"dropped_contam": 0, "dropped_near_dup": 0, "eval_docs": 0}
    else:
        corpus = build_eval_corpus(
            domain,
            max_per_benchmark=max_per_benchmark,
            injected=injected_corpus,
        )
        if not corpus.complete and not dry_run:
            raise ValueError("a capped benchmark corpus is only for --dry-run; remove --max-per-benchmark to rewrite data")
        annotated, deco_stats = annotate_decontam(rows, corpus)
    summary["decontam"] = deco_stats

    skip_ids = {
        str(r.get("id") or "")
        for r in annotated
        if _decontam_failed(r) and r.get("id")
    }

    if skip_passk:
        for side in annotated:
            check = dict(side.get("check") or {})
            check["student"] = {
                "method": "student_pass_at_k",
                "ok": True,
                "detail": "skipped",
                "keep_band": not _decontam_failed(side),
                "pass_rate": None,
            }
            side["check"] = check
        pass_stats = {
            "scored_ids": 0,
            "dropped_easy": 0,
            "dropped_hard": 0,
            "kept_band_ids": len(group_by_id(annotated)) - len(skip_ids),
            "band_histogram": {},
            "kept_ids": sorted(
                rid for rid in group_by_id(annotated) if rid not in skip_ids
            ),
        }
    else:
        client, spec, temp, max_tokens = open_student(
            cfg, student_model, factory=factory
        )
        annotated, pass_stats = annotate_pass_at_k(
            annotated,
            client=client,
            spec=spec,
            k=pass_k,
            temperature=temp,
            max_tokens=max_tokens,
            drop_extremes=drop_extremes,
            n_limit=n_limit,
            skip_ids=skip_ids,
        )
    summary["pass_at_k"] = {
        k: v for k, v in pass_stats.items() if k != "kept_ids"
    }
    summary["student_model"] = student_model
    summary["pass_k"] = pass_k
    summary["drop_extremes"] = drop_extremes

    keep_ids = surviving_ids(annotated)
    summary["kept"] = len(keep_ids)
    summary["dropped_contam"] = deco_stats.get("dropped_contam", 0)
    summary["dropped_near_dup"] = deco_stats.get("dropped_near_dup", 0)
    summary["dropped_easy"] = pass_stats.get("dropped_easy", 0)
    summary["dropped_hard"] = pass_stats.get("dropped_hard", 0)
    summary["band_histogram"] = pass_stats.get("band_histogram") or {}

    train = build_filtered_train(annotated, keep_ids)
    summary["train_rows"] = len(train)

    if dry_run:
        summary["status"] = "dry_run"
        return summary

    write_jsonl(sidecar_path, annotated)
    write_jsonl(train_path, train)
    export_summary = write_exports(out_dir, sidecar_rows=annotated)
    summary["exports"] = export_summary.get("exports") or {}
    summary["status"] = "ok"
    log(
        f"filter done domain={domain} kept_ids={len(keep_ids)} "
        f"train={len(train)} deco={deco_stats} pass={summary['pass_at_k']}"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Decontaminate + pass@k-filter a synth domain out dir."
    )
    p.add_argument("--domain", default="physics")
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument(
        "--student-model",
        default=None,
        help="named model in synth/config.yaml used as the pass@k student "
        "(default: limits.student_model)",
    )
    p.add_argument("--pass-k", type=int, default=None)
    p.add_argument(
        "--drop-extremes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="drop pass_rate==0 and pass_rate>=0.75 (default: limits.drop_extremes)",
    )
    p.add_argument(
        "--n-limit",
        type=int,
        default=None,
        help="score at most N unique ids (cost control)",
    )
    p.add_argument(
        "--max-per-benchmark",
        type=int,
        default=None,
        help="cap Hub eval texts loaded per benchmark",
    )
    p.add_argument("--skip-decontam", action="store_true")
    p.add_argument("--skip-passk", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="annotate in memory only")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()
    cfg = apply_cli_overrides(
        cfg,
        student_model=args.student_model,
        pass_k=args.pass_k,
        drop_extremes=args.drop_extremes,
    )
    student_model = args.student_model or cfg.limits.student_model
    pass_k = int(args.pass_k if args.pass_k is not None else cfg.limits.pass_k)
    drop_extremes = (
        cfg.limits.drop_extremes if args.drop_extremes is None else bool(args.drop_extremes)
    )
    cfg.model(student_model)
    out_dir = Path(args.out_root) / args.domain
    try:
        summary = filter_domain(
            domain=args.domain,
            out_dir=out_dir,
            cfg=cfg,
            student_model=student_model,
            pass_k=pass_k,
            drop_extremes=drop_extremes,
            n_limit=args.n_limit,
            max_per_benchmark=args.max_per_benchmark,
            skip_passk=args.skip_passk,
            skip_decontam=args.skip_decontam,
            dry_run=args.dry_run,
        )
    except Exception as exc:  # noqa: BLE001 — CLI surface
        sys.stderr.write(f"error: {exc}\n")
        return 1
    sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
