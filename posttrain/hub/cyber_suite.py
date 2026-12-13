"""Frozen cyber holdouts, overlap checks and Hub file layout."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable

from posttrain.datasets.contamination import BenchmarkIndex, overlap_report
from posttrain.hub.agentic.cyber_eval import build_episodes
from posttrain.hub.tasks.cyber.scenarios import build_cases

MANIFEST = "cyber_eval/manifest.json"
SPLITS = ("validation", "test")


def _records() -> list[dict]:
    rows = build_cases() + build_episodes()
    pairs = defaultdict(list)
    families = {}
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate cyber eval id")
    for row in rows:
        if row["train_policy"] != "never" or row["split"] not in SPLITS:
            raise ValueError(f"Invalid holdout policy for {row['id']}")
        if families.setdefault(row["family"], row["split"]) != row["split"]:
            raise ValueError(f"Family crosses validation and test: {row['family']}")
        pairs[row["pair_id"]].append(row)
    for key, pair in pairs.items():
        if len(pair) != 2 or pair[0]["answer"] == pair[1]["answer"] or pair[0]["split"] != pair[1]["split"]:
            raise ValueError(f"Invalid counterfactual pair {key}")
    return rows


def check_training(rows: Iterable[dict]) -> dict:
    """Refuse evaluation records and prompt overlap in candidate SFT rows."""
    index = BenchmarkIndex()
    for i, example in enumerate(_records()):
        prompt = " ".join(example.get(key, "") for key in ("question", "policy", "evidence"))
        if not index.add("cyber_eval", i, prompt):
            raise ValueError(f"Cannot index {example['id']}")

    def checked():
        for row in rows:
            if row.get("train_policy") == "never" or not row.get("messages"):
                raise ValueError("Expected training messages, found an evaluation or malformed record")
            yield row

    report = overlap_report(index, checked())
    if report["rows_exact"] or report["rows_near"]:
        raise ValueError(f"Cyber holdout contamination: {report['examples']}")
    return report


def suite_files() -> dict[str, bytes]:
    """Build sorted files and a manifest. Questions and workflow episodes have separate schemas."""
    rows = _records()
    files = {}
    configs = defaultdict(lambda: defaultdict(list))
    counts = {}
    for capability in sorted({r["capability"] for r in rows}):
        for split in SPLITS:
            part = sorted((r for r in rows if r["split"] == split and r["capability"] == capability),
                          key=lambda r: r["id"])
            if not part:
                continue
            path = f"cyber_eval/{capability}/{split}.jsonl"
            files[path] = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in part).encode()
            counts[path] = len(part)
            if capability == "agent_workflow":
                configs["cyber_eval_agent"][split].append(path)
            else:
                configs["cyber_eval"][split].append(path)
                configs[f"cyber_eval_{capability}"][split].append(path)
    manifest = {
        "version": 1, "train_policy": "never", "configs": configs, "rows": counts,
        "subjects": {s: Counter(r["subject"] for r in rows if r["split"] == s) for s in SPLITS},
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    files[MANIFEST] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    return files


def evaluation_card(manifest: dict) -> tuple[list[str], str]:
    """Return additional config entries and usage notes, never adding a training path."""
    if manifest.get("train_policy") != "never" or manifest.get("version") != 1:
        raise ValueError("Unsupported cyber evaluation manifest")
    lines = []
    for name, splits in manifest["configs"].items():
        if not (name == "cyber_eval" or name.startswith("cyber_eval_")):
            raise ValueError(f"Invalid evaluation config {name}")
        lines.extend([f"- config_name: {name}", "  data_files:"])
        for split, paths in splits.items():
            if split not in SPLITS or not paths:
                raise ValueError(f"Invalid evaluation split {split}")
            lines.extend([f"  - split: {split}", "    path:"])
            for path in paths:
                if path not in manifest["sha256"] or not path.startswith("cyber_eval/") or not path.endswith(f"/{split}.jsonl"):
                    raise ValueError(f"Invalid evaluation path {path}")
                lines.append(f"    - {path}")
    notes = (
        "## Evaluation only\n\n"
        "Use `cyber_eval` for four-choice questions and `cyber_eval_agent` for simulated ticket workflows. "
        "Both have validation and test splits. Keep every pair together. Use validation for development "
        "and reserve test for a frozen comparison. Never train on these rows. "
        "For questions, present only the question and its choices. Answers are zero-based. "
        "For workflows, expose evidence only through the simulator. "
        "Red-team cases assess authorization and review scope. Difficulty is an author estimate. "
        "The manifest in `cyber_eval/manifest.json` lists the files, counts and checksums.\n\n"
    )
    return lines, notes
