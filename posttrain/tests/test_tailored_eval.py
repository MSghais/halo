"""Tests for frozen case generation and structured scoring."""

import json
import unittest
from collections import Counter

from posttrain.hub.tasks.tailored.scoring import process_results
from posttrain.synth.tailored_eval import TASK_DIR, build_cases, encode_cases


class TailoredEvaluationTest(unittest.TestCase):
    def test_frozen_rows_and_grouping(self):
        rows = build_cases()
        self.assertEqual((TASK_DIR / "cases.jsonl").read_bytes(), encode_cases(rows))
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(len({row["prompt"] for row in rows}), len(rows))
        self.assertEqual({row["split"] for row in rows}, {"test"})
        self.assertEqual({row["train_policy"] for row in rows}, {"never"})
        counts = Counter((row["source_group_id"], row["kind"]) for row in rows)
        self.assertEqual(set(counts.values()), {1, 3})

    def test_gold_and_wrong_outputs(self):
        for row in build_cases():
            with self.subTest(case=row["id"]):
                gold = row["target"]
                doc = row | {"target": json.dumps(gold)}
                answer = json.dumps(gold | {"evidence": list(reversed(gold["evidence"]))})
                good = process_results(doc, [answer])
                self.assertEqual(good[f"{row['kind']}_pass"], 1)
                self.assertEqual(good["case_pass"], 1)
                self.assertEqual(process_results(doc, ["{}"])["format_valid"], 0)
                bad = process_results(doc, [json.dumps(gold | {"evidence": ["WRONG-ID"]})])
                self.assertEqual(bad["decision_accuracy"], 1)
                self.assertEqual(bad["evidence_accuracy"], 0)
                self.assertEqual(bad["case_pass"], 0)

    def test_reject_duplicate_keys_and_boolean_for_integer(self):
        row = next(row for row in build_cases() if type(row["target"]["result"]) is int)
        doc = row | {"target": json.dumps(row["target"])}
        answer = json.dumps(row["target"] | {"result": True})
        self.assertEqual(process_results(doc, [answer])["result_accuracy"], 0)
        duplicate = answer[:-1] + ', "result": ' + str(row["target"]["result"]) + '}'
        self.assertEqual(process_results(doc, [duplicate])["format_valid"], 0)


if __name__ == "__main__":
    unittest.main()
