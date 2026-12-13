"""Select the eval rows that separate models, and compare a base and a tuned model on every row and on a selection.

Reads lm-eval eval directories (``samples_<task>.jsonl`` + ``results.json``, as ``release_app.py::evaluate`` writes
them). No GPU and no new generation: difficulty comes from reference models' saved predictions.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = "halo-row-selection/v1"
MODES = ("band", "disagree")
BOOTSTRAP_RESAMPLES = 2000


def _row_key(row: dict) -> str:
    return f"{row['doc_id']}:{row['doc_hash']}"


def _choice_probability(row: dict, correct: float) -> float:
    """Probability the model puts on the target among the choices for a log-likelihood row, else its score."""
    target, choices = row.get("target"), row.get("filtered_resps")
    if (isinstance(target, int) and not isinstance(target, bool) and isinstance(choices, list) and choices
            and all(isinstance(c, list) and c and isinstance(c[0], (int, float)) for c in choices)
            and 0 <= target < len(choices)):
        logs = [float(c[0]) for c in choices]
        top = max(logs)
        weights = [math.exp(value - top) for value in logs]
        return weights[target] / sum(weights)
    return correct


def load_eval_dir(path: Path) -> dict:
    """Per-task rows of one eval directory: ``{task: {key: (correct, p_correct)}}`` plus its identity.

    Raises ValueError on a directory with no samples or a row that carries no metric value.
    """
    files = sorted(path.glob("samples_*.jsonl"))
    if not files:
        raise ValueError(f"{path}: no samples_*.jsonl; fetch the eval directory with `modal volume get`")
    summary = json.loads((path / "results.json").read_text()) if (path / "results.json").is_file() else {}
    tasks = {}
    for file in files:
        rows = {}
        with file.open() as stream:
            for line in stream:
                row = json.loads(line)
                metric = row["metrics"][0]
                if not isinstance(row.get(metric), (int, float)):
                    raise ValueError(f"{file}: doc {row['doc_id']} has no value for metric {metric!r}")
                correct = float(row[metric])
                rows[_row_key(row)] = (correct, _choice_probability(row, correct))
        tasks[file.stem.removeprefix("samples_")] = rows
    model = summary.get("model") or {}
    return {
        "path": str(path),
        "label": summary.get("label") or path.name,
        "model": model.get("pretrained"),
        "revision": summary.get("model_revision"),
        "seed": summary.get("seed"),
        "tasks": tasks,
    }


def select(references: Sequence[dict], mode: str, easy_prob: float, keep_unsolved: bool) -> dict:
    """Frozen row selection from reference models' predictions.

    ``band`` drops rows every reference solves with mean target probability at least ``easy_prob`` (too easy) and,
    unless ``keep_unsolved``, rows no reference solves (often a wrong key or an ambiguous question). ``disagree``
    keeps only rows the references split on, and needs at least two of them. Only rows every reference scored count.
    """
    if mode == "disagree" and len(references) < 2:
        raise ValueError("mode 'disagree' needs at least two reference eval directories")
    names = set.intersection(*(set(ref["tasks"]) for ref in references))
    if not names:
        raise ValueError("the reference directories share no task")
    tasks = {}
    for task in sorted(names):
        keys = sorted(set.intersection(*(set(ref["tasks"][task]) for ref in references)))
        kept, easy, unsolved = [], 0, 0
        for key in keys:
            scores = [ref["tasks"][task][key] for ref in references]
            solved = [correct >= 0.5 for correct, _ in scores]
            if mode == "disagree":
                if any(solved) and not all(solved):
                    kept.append(key)
                continue
            if all(solved) and sum(p for _, p in scores) / len(scores) >= easy_prob:
                easy += 1
            elif not any(solved) and not keep_unsolved:
                unsolved += 1
            else:
                kept.append(key)
        tasks[task] = {"rows": len(keys), "kept": kept, "dropped_easy": easy, "dropped_unsolved": unsolved}
    return {
        "schema": SCHEMA,
        "mode": mode,
        "easy_prob": easy_prob,
        "keep_unsolved": keep_unsolved,
        "created_at": datetime.now(UTC).isoformat(),
        "references": [{k: ref[k] for k in ("path", "label", "model", "revision", "seed")} for ref in references],
        "tasks": tasks,
    }


def _paired_delta(base: list[float], tuned: list[float], rng: random.Random) -> dict:
    n = len(base)
    diffs = [t - b for b, t in zip(base, tuned, strict=True)]
    delta = sum(diffs) / n
    boot = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP_RESAMPLES))
    low, high = boot[int(0.025 * BOOTSTRAP_RESAMPLES)], boot[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]
    half = (high - low) / 2
    return {
        "n": n, "base": sum(base) / n, "tuned": sum(tuned) / n, "delta": delta, "ci95": [low, high],
        "signal": delta / half if half else (math.inf if delta else 0.0),
        "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs),
    }


def _same_model(a: dict, b: dict) -> bool:
    return a["model"] is not None and a["model"] == b["model"] and a["revision"] == b["revision"]


def compare(base: dict, tuned: dict, selections: Sequence[dict], allow_self_selection: bool) -> dict:
    """Paired base-vs-tuned deltas per task on all shared rows and on each selection's rows.

    Raises ValueError when a selection used the compared base model as a reference (rows picked for the base's
    failures inflate any delta) unless ``allow_self_selection``, which marks that column biased.
    """
    biased = []
    for selection in selections:
        if any(_same_model(base, ref) or _same_model(tuned, ref) for ref in selection["references"]):
            if not allow_self_selection:
                raise ValueError(
                    f"selection {selection['mode']!r} was built from the compared model's own predictions, which "
                    "inflates the delta (regression to the mean); select with other reference models, or pass "
                    "--allow-self-selection to show it as a biased diagnostic"
                )
            biased.append(selection["mode"])
    rng = random.Random(0)
    tasks = {}
    for task in sorted(set(base["tasks"]) & set(tuned["tasks"])):
        shared = sorted(set(base["tasks"][task]) & set(tuned["tasks"][task]))
        if not shared:
            continue
        columns = {"all": shared}
        for index, selection in enumerate(selections):
            if task in selection["tasks"]:
                kept = set(selection["tasks"][task]["kept"])
                columns[f"{selection['mode']}#{index}"] = [key for key in shared if key in kept]
        tasks[task] = {
            name: _paired_delta([base["tasks"][task][k][0] for k in keys],
                                [tuned["tasks"][task][k][0] for k in keys], rng) if keys else {"n": 0}
            for name, keys in columns.items()
        }
    return {"base": base["label"], "tuned": tuned["label"], "biased": biased, "tasks": tasks}


def _print_selection(selection: dict) -> None:
    print(f"mode={selection['mode']} references={[ref['label'] for ref in selection['references']]}")
    print(f"{'task':32} {'rows':>5} {'kept':>5} {'easy':>5} {'unsolved':>8}")
    for task, info in selection["tasks"].items():
        print(f"{task:32} {info['rows']:5d} {len(info['kept']):5d} {info['dropped_easy']:5d} "
              f"{info['dropped_unsolved']:8d}")


def _print_comparison(report: dict) -> None:
    print(f"base={report['base']}  tuned={report['tuned']}")
    if report["biased"]:
        print(f"BIASED (selected on the compared model's own predictions): {report['biased']}")
    print(f"{'task':28} {'rows':12} {'n':>5} {'base':>6} {'tuned':>6} {'delta':>7} {'95% CI':>17} "
          f"{'signal':>6} {'+/-':>7}")
    for task, columns in report["tasks"].items():
        for name, stats in columns.items():
            if not stats["n"]:
                print(f"{task:28} {name:12} {0:5d}")
                continue
            low, high = stats["ci95"]
            print(f"{task:28} {name:12} {stats['n']:5d} {stats['base']:6.3f} {stats['tuned']:6.3f} "
                  f"{stats['delta']:+7.3f} [{low:+.3f},{high:+.3f}] {stats['signal']:6.2f} "
                  f"{stats['wins']:3d}/{stats['losses']:<3d}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    chooser = commands.add_parser("select", help="freeze a row selection from reference models' eval directories")
    chooser.add_argument("--reference", nargs="+", type=Path, required=True,
                         help="eval directories of reference models (a ladder of sizes, not the compared base)")
    chooser.add_argument("--mode", choices=MODES, default="band")
    chooser.add_argument("--easy-prob", type=float, default=0.9,
                         help="band: a row all references solve at this mean target probability or above is too easy")
    chooser.add_argument("--keep-unsolved", action="store_true",
                         help="band: keep rows no reference solves (default drops them as suspect)")
    chooser.add_argument("--out", type=Path, required=True)
    scorer = commands.add_parser("compare", help="paired base-vs-tuned deltas on all rows and on each selection")
    scorer.add_argument("--baseline", type=Path, required=True)
    scorer.add_argument("--trained", type=Path, required=True)
    scorer.add_argument("--selection", nargs="*", type=Path, default=[])
    scorer.add_argument("--allow-self-selection", action="store_true")
    scorer.add_argument("--json", type=Path, help="also write the report here")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "select":
        if not 0.0 <= args.easy_prob <= 1.0:
            parser.error("--easy-prob must lie in [0, 1]")
        selection = select([load_eval_dir(p) for p in args.reference], args.mode, args.easy_prob, args.keep_unsolved)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(selection, indent=2) + "\n")
        _print_selection(selection)
        print(f"wrote {args.out}")
        return
    selections = [json.loads(path.read_text()) for path in args.selection]
    for path, selection in zip(args.selection, selections, strict=True):
        if selection.get("schema") != SCHEMA:
            raise ValueError(f"{path}: not a {SCHEMA} selection")
    report = compare(load_eval_dir(args.baseline), load_eval_dir(args.trained), selections, args.allow_self_selection)
    _print_comparison(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
