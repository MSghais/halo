"""small_train scores must be real scores, kept base and tuned, under a run id naming the domain."""

import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "small_train"))

import cells  # noqa: E402
import data  # noqa: E402
import modal_app  # noqa: E402
import trackio_metrics  # noqa: E402


def scores(strict, flexible):
    return {"metrics": {"sample_len": 10, "exact_match,strict-match": strict,
                        "exact_match_stderr,strict-match": 0.1, "exact_match,flexible-extract": flexible}}


class MetricTests(unittest.TestCase):
    def test_modal_training_uses_a_separate_trackio_project(self):
        cfg = {"project": "halo-small-train"}
        with (
            TemporaryDirectory() as cache,
            patch.dict(modal_app.os.environ),
            patch.object(modal_app, "HF_CACHE_PATH", cache),
            patch.object(modal_app, "runs_vol"),
            patch.object(modal_app, "hf_cache_vol"),
            patch.object(modal_app, "_core") as core,
        ):
            modal_app.remote_train.local(cfg)

            core.return_value.run.assert_called_once_with(
                {"project": "halo-small-train-modal"}, Path(modal_app.RUNS_PATH)
            )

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
        result = {"eval_loss": {"base": 1.0, "tuned": 0.5, "delta": -0.5},
                  "lm_eval": {"tasks": {"gsm8k": data.compare_scores(
                      {"gsm8k": scores(0.1, 0.4)}, {"gsm8k": scores(0.4, 0.5)})["gsm8k"],
                      "arc_easy": {"metric": "sample_len", "base": 50.0, "tuned": 50.0}}}}
        arms = cells.eval_arms(result)
        self.assertIn("score/loss/heldout", arms["base"])
        self.assertIn("score/perplexity/heldout", arms["base"])
        self.assertIn("score/perplexity/heldout", arms["tuned"])
        self.assertAlmostEqual(arms["base"]["score/perplexity/heldout"], math.e)
        self.assertAlmostEqual(arms["tuned"]["score/perplexity/heldout"], math.exp(0.5))
        self.assertEqual(arms["tuned"]["score/delta/loss/heldout"], -0.5)
        self.assertNotIn("score/delta/loss/heldout", arms["base"])
        self.assertEqual(arms["tuned"]["score/gsm8k/exact_match_flexible-extract"], 0.5)
        self.assertEqual(
            set(arms["base"]),
            {
                "score/loss/heldout",
                "score/perplexity/heldout",
                "score/gsm8k/exact_match_strict-match",
                "score/gsm8k/exact_match_flexible-extract",
            },
        )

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

    def test_trackio_run_config_includes_recipe_scalars(self):
        cfg = {
            "domain": "math",
            "student": "minicpm5-1b",
            "mode": "qlora",
            "n_train": 128,
            "n_eval": 32,
            "lr": 2e-4,
            "lora_r": 16,
            "max_length": 2048,
            "batch_size": 1,
            "grad_accum": 8,
            "trackio_run": "stable",
        }
        out = cells.trackio_run_config(cfg, arm="train")
        self.assertEqual(out["n_train"], 128)
        self.assertEqual(out["lr"], 2e-4)
        self.assertEqual(out["trackio_run"], "stable")
        self.assertEqual(out["arm"], "train")

    def test_stable_trackio_name_has_no_stamp_unique_keeps_filesystem_stamp(self):
        cfg = {"domain": "math", "student": "minicpm5-1b", "mode": "qlora", "trackio_run": "stable"}
        fs_id = cells.run_id(cfg)
        self.assertTrue(fs_id.startswith("minicpm5-1b_math_qlora_"), fs_id)
        self.assertNotEqual(cells.trackio_run_name(cfg), fs_id)
        self.assertEqual(cells.trackio_run_name(cfg), "minicpm5-1b_math_qlora")
        unique = {**cfg, "trackio_run": "unique", "run_id": fs_id}
        self.assertEqual(cells.trackio_run_name(unique), fs_id)

    def test_perplexity_and_enrich_helpers(self):
        self.assertEqual(trackio_metrics.perplexity(0.0), 1.0)
        self.assertIsNone(trackio_metrics.perplexity(float("nan")))
        self.assertIsNone(trackio_metrics.perplexity(1000.0))
        logs = trackio_metrics.enrich_eval_logs({"eval_heldout_loss": 0.0, "eval_math_loss": 1.0})
        self.assertEqual(logs["eval_heldout_perplexity"], 1.0)
        self.assertAlmostEqual(logs["eval_math_perplexity"], math.e)
        train = trackio_metrics.enrich_train_logs(
            {"loss": 0.0},
            tokens_per_step=100,
            tokens_seen=500,
            step_seconds=2.0,
            peak_mem_gb=3.5,
        )
        self.assertEqual(train["perplexity"], 1.0)
        self.assertEqual(train["tokens_per_step"], 100)
        self.assertEqual(train["tokens_seen"], 500)
        self.assertEqual(train["tokens_per_second"], 50.0)
        self.assertEqual(train["peak_mem_gb"], 3.5)
        self.assertEqual(
            trackio_metrics.dataset_metric_payload({"tokens": 10, "supervised_tokens": 4}),
            {"dataset_tokens": 10, "dataset_supervised_tokens": 4},
        )


if __name__ == "__main__":
    unittest.main()
