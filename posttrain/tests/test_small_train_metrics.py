"""small_train scores must be real scores, kept base and tuned, under a run id naming the domain."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "small_train"))

import cells  # noqa: E402
import data  # noqa: E402


def scores(strict, flexible):
    return {"metrics": {"sample_len": 10, "exact_match,strict-match": strict,
                        "exact_match_stderr,strict-match": 0.1, "exact_match,flexible-extract": flexible}}


class MetricTests(unittest.TestCase):
    def test_unlisted_task_never_reports_the_sample_count(self):
        key, value = data.headline_metric("not_in_benchmarks", {"sample_len": 50, "acc,none": 0.44})
        self.assertEqual((key, value), ("acc,none", 0.44))

    def test_every_score_is_compared_base_to_tuned(self):
        row = data.compare_scores({"gsm8k": scores(0.1, 0.4)}, {"gsm8k": scores(0.4, 0.5)})["gsm8k"]
        self.assertEqual((row["metric"], row["base"], row["tuned"]), ("exact_match,strict-match", 0.1, 0.4))
        self.assertEqual(set(row["metrics"]), {"exact_match,strict-match", "exact_match,flexible-extract"})
        self.assertEqual(row["metrics"]["exact_match,flexible-extract"], {"base": 0.4, "tuned": 0.5, "delta": 0.1})

    def test_source_runs_are_named_by_domain_and_student(self):
        run = cells.run_id({"sources": ["math_gsm8k_train"], "student": "minicpm5-1b", "mode": "qlora"})
        self.assertIn("_math_src-math_gsm8k_train_minicpm5-1b_qlora", run)


if __name__ == "__main__":
    unittest.main()
