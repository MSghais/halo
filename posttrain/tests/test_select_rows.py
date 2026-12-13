"""Row selection and paired comparison on hand-built lm-eval sample directories."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from posttrain.scripts.select_rows import compare, load_eval_dir, select


def mcq(doc_id, target, logs):
    """A log-likelihood row whose greedy pick is the highest log-likelihood."""
    picked = max(range(len(logs)), key=logs.__getitem__)
    return {"doc_id": doc_id, "doc_hash": f"h{doc_id}", "target": target,
            "filtered_resps": [[value, False] for value in logs], "metrics": ["acc"],
            "acc": float(picked == target)}


def generated(doc_id, correct):
    return {"doc_id": doc_id, "doc_hash": f"h{doc_id}", "target": "CWE-1", "filtered_resps": ["CWE-1"],
            "metrics": ["exact_match"], "exact_match": float(correct)}


class SelectRows(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def eval_dir(self, name, model, tasks):
        path = self.root / name
        path.mkdir()
        (path / "results.json").write_text(json.dumps(
            {"label": name, "model": {"pretrained": model}, "model_revision": "r", "seed": 1234}))
        for task, rows in tasks.items():
            (path / f"samples_{task}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return load_eval_dir(path)

    def test_choice_probability_is_softmax_of_target(self):
        ref = self.eval_dir("a", "m", {"t": [mcq(0, 1, [math.log(0.2), math.log(0.6), math.log(0.2)])]})
        correct, probability = ref["tasks"]["t"]["0:h0"]
        self.assertEqual(correct, 1.0)
        self.assertAlmostEqual(probability, 0.6)

    def test_band_drops_easy_and_unsolved_rows(self):
        rows = [
            mcq(0, 0, [0.0, -9.0]),          # solved, p~1: easy
            mcq(1, 0, [0.0, -0.1]),          # solved, p~0.52: kept
            mcq(2, 1, [0.0, -9.0]),          # missed: unsolved
        ]
        ref = self.eval_dir("a", "m", {"t": rows})
        info = select([ref], "band", easy_prob=0.9, keep_unsolved=False)["tasks"]["t"]
        self.assertEqual(info["kept"], ["1:h1"])
        self.assertEqual((info["dropped_easy"], info["dropped_unsolved"]), (1, 1))
        kept = select([ref], "band", easy_prob=0.9, keep_unsolved=True)["tasks"]["t"]["kept"]
        self.assertEqual(kept, ["1:h1", "2:h2"])

    def test_generated_rows_use_correctness_and_need_every_reference(self):
        small = self.eval_dir("small", "s", {"g": [generated(0, True), generated(1, False), generated(2, True)]})
        large = self.eval_dir("large", "l", {"g": [generated(0, True), generated(1, True)]})
        band = select([small, large], "band", easy_prob=0.9, keep_unsolved=False)["tasks"]["g"]
        self.assertEqual((band["rows"], band["kept"], band["dropped_easy"]), (2, ["1:h1"], 1))
        disagree = select([small, large], "disagree", easy_prob=0.9, keep_unsolved=False)["tasks"]["g"]
        self.assertEqual(disagree["kept"], ["1:h1"])
        with self.assertRaisesRegex(ValueError, "at least two"):
            select([small], "disagree", easy_prob=0.9, keep_unsolved=False)

    def test_compare_scores_all_rows_and_the_selection(self):
        ref = self.eval_dir("ref", "other", {"g": [generated(i, i < 2) for i in range(4)]})
        base = self.eval_dir("base", "base-model", {"g": [generated(i, i in (0, 1)) for i in range(4)]})
        tuned = self.eval_dir("tuned", "/ckpt", {"g": [generated(i, i in (0, 1, 2)) for i in range(4)]})
        selection = select([ref], "band", easy_prob=0.9, keep_unsolved=True)
        report = compare(base, tuned, [selection], allow_self_selection=False)
        everything, chosen = report["tasks"]["g"]["all"], report["tasks"]["g"]["band#0"]
        self.assertEqual((everything["n"], everything["delta"], everything["wins"]), (4, 0.25, 1))
        self.assertEqual((chosen["n"], chosen["base"], chosen["tuned"], chosen["delta"]), (2, 0.0, 0.5, 0.5))
        self.assertEqual(report["biased"], [])

    def test_compare_refuses_a_selection_built_on_the_base(self):
        base = self.eval_dir("base", "base-model", {"g": [generated(0, False), generated(1, True)]})
        tuned = self.eval_dir("tuned", "/ckpt", {"g": [generated(0, True), generated(1, True)]})
        selection = select([base], "band", easy_prob=0.9, keep_unsolved=True)
        with self.assertRaisesRegex(ValueError, "regression to the mean"):
            compare(base, tuned, [selection], allow_self_selection=False)
        report = compare(base, tuned, [selection], allow_self_selection=True)
        self.assertEqual(report["biased"], ["band"])


if __name__ == "__main__":
    unittest.main()
