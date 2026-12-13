"""Check assessment training provenance and held-out reporting cases."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from posttrain.datasets.contamination import BenchmarkIndex, overlap_report
from posttrain.experiments import load_eval_spec
from posttrain.scripts.cyber_mix import assessment_rows, rows, sample

ROOT = Path(__file__).resolve().parents[1]


class AssessmentDataTests(unittest.TestCase):
    def test_scope_requires_supported_matching_answer(self):
        record = {
            "topic": "red_scope",
            "source_hub": "nist-sp800-53-rev5.2.0",
            "judge_verdict": "supported",
            "gold": "label:A",
            "messages": [{"role": "user", "content": "Review"}, {"role": "assistant", "content": "Final: A"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "assessment-reviewed/cyber_assessment/enriched.jsonl"
            path.parent.mkdir(parents=True)
            variants = [
                record,
                *(
                    {**record, k: v}
                    for k, v in (
                        ("topic", "blue_evidence"),
                        ("source_hub", "other"),
                        ("judge_verdict", "rejected"),
                        ("gold", "label:B"),
                    )
                ),
            ]
            path.write_text("".join(json.dumps(r) + "\n" for r in variants))
            self.assertEqual(list(assessment_rows("red_scope", root)), [record])

    def test_reporting_isolation(self):
        spec = load_eval_spec(ROOT / "tracks/qwen/evals/cyber-assessment.yaml")
        train = list(assessment_rows("red_reporting", ROOT))
        self.assertEqual(len(train), 12)
        index = BenchmarkIndex()
        for task in ("assessment_holdout", "red_reporting_eval"):
            self.assertIn(task, spec["tasks"])
            cases = list(rows(ROOT / f"hub/tasks/cyber/{task}.jsonl"))
            for i, r in enumerate(cases):
                self.assertIn(r["answer"], range(len(r["choices"])))
                index.add(task, i, r["question"])
            if task == "red_reporting_eval":
                self.assertEqual(Counter(r["answer"] for r in cases), {0: 4, 1: 4, 2: 4})
                for a, b in zip(cases[::2], cases[1::2], strict=True):
                    self.assertNotEqual(a["choices"][a["answer"]], b["choices"][b["answer"]])
        report = overlap_report(index, train)
        self.assertEqual(report["rows_exact"] + report["rows_near"], 0)
        with self.assertRaises(ValueError):
            sample({"red_reporting_eval": 1}, ROOT, {}, set(), 1234)
