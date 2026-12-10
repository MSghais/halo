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
        self.assertTrue(run.startswith("minicpm5-1b_math_src-math_gsm8k_train_qlora_"), run)

    def test_eval_arms_share_metric_names_and_drop_counts(self):
        result = {"eval_loss": {"base": 1.0, "tuned": 0.5},
                  "lm_eval": {"tasks": {"gsm8k": data.compare_scores(
                      {"gsm8k": scores(0.1, 0.4)}, {"gsm8k": scores(0.4, 0.5)})["gsm8k"],
                      "arc_easy": {"metric": "sample_len", "base": 50.0, "tuned": 50.0}}}}
        arms = cells.eval_arms(result)
        self.assertEqual(set(arms["base"]), set(arms["tuned"]))
        self.assertEqual(set(arms["base"]), {"score/loss/heldout", "score/gsm8k/exact_match_strict-match",
                                             "score/gsm8k/exact_match_flexible-extract"})
        self.assertEqual(arms["tuned"]["score/gsm8k/exact_match_flexible-extract"], 0.5)

    def test_trackio_run_config_stamps_train_and_eval_arms(self):
        cfg = {"domain": "math", "student": "minicpm5-1b", "mode": "qlora"}
        train = cells.trackio_run_config(cfg, arm="train")
        self.assertEqual(train, {"domain": "math", "student": "minicpm5-1b", "mode": "qlora", "arm": "train"})
        tuned = cells.trackio_run_config(cfg, arm="tuned", student="other")
        self.assertEqual(tuned["arm"], "tuned")
        self.assertEqual(tuned["student"], "other")
        source_only = cells.trackio_run_config(
            {"domain": None, "sources": ["math_gsm8k_train"], "student": "qwen2.5-0.5b", "mode": "lora"},
            arm="base",
        )
        self.assertEqual(source_only["domain"], "math")
        self.assertEqual(source_only["arm"], "base")

    def test_stable_trackio_name_has_no_stamp_unique_keeps_filesystem_stamp(self):
        cfg = {"domain": "math", "student": "minicpm5-1b", "mode": "qlora", "trackio_run": "stable"}
        fs_id = cells.run_id(cfg)
        self.assertTrue(fs_id.startswith("minicpm5-1b_math_qlora_"), fs_id)
        self.assertNotEqual(cells.trackio_run_name(cfg), fs_id)
        self.assertEqual(cells.trackio_run_name(cfg), "minicpm5-1b_math_qlora")
        unique = {**cfg, "trackio_run": "unique", "run_id": fs_id}
        self.assertEqual(cells.trackio_run_name(unique), fs_id)


if __name__ == "__main__":
    unittest.main()
