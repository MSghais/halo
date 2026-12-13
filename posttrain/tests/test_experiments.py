"""Matched comparisons must retain repeats and reject incomparable evaluations."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrain.experiments import (
    baseline_cache_key,
    compare_evaluations,
    heldout_loss,
    lm_eval_model_name,
    load_eval_spec,
    resolve_task_chat,
    resolve_task_limits,
    summary_limit,
)


def evaluation(seed, score, subject="baseline"):
    return {
        "schema": "halo-eval/v1", "subject": subject, "seed": seed,
        "tasks_requested": ["gsm8k"], "limit": None, "apply_chat_template": True,
        "num_fewshot_override": 5, "harness": "lm-eval", "lm_eval_version": "0.4.13",
        "halo_image": "halo:hopper-1.3.0",
        "tasks": {"gsm8k": {
            "n": 100, "n_original": 100, "num_fewshot": 5, "version": 3,
            "parent": None, "subtasks": None,
            "metrics": {"exact_match,strict-match": {"value": score, "stderr": None}},
        }},
    }


class BackendTests(unittest.TestCase):
    def test_composite_backends(self):
        self.assertEqual(lm_eval_model_name("inkling2_loop"), "inkling2_loop")
        self.assertEqual(lm_eval_model_name("mistral3"), "mistral3")
        for model_type in ("ministral3", "gemma3", "llama", None):
            with self.subTest(model_type=model_type):
                self.assertEqual(lm_eval_model_name(model_type), "hf")


class ComparisonTests(unittest.TestCase):
    def test_pairs_by_seed_and_retains_negative_results(self):
        result = compare_evaluations(
            [evaluation(2, 0.6), evaluation(1, 0.4)],
            [evaluation(1, 0.5, "run"), evaluation(2, 0.4, "run")],
        )
        metric = result["tasks"]["gsm8k"]["metrics"]["exact_match,strict-match"]
        self.assertEqual([row["seed"] for row in metric["per_seed"]], [1, 2])
        self.assertAlmostEqual(metric["delta_mean"], -0.05)
        self.assertEqual(result["repeats"], 2)

    def test_rejects_duplicate_and_missing_seeds(self):
        for before, after in (
            ([evaluation(1, 0.4)] * 2, [evaluation(1, 0.5, "run")]),
            ([evaluation(1, 0.4)], [evaluation(2, 0.5, "run")]),
        ):
            with self.subTest(before=before), self.assertRaises(ValueError):
                compare_evaluations(before, after)

    def test_rejects_incompatible_settings_and_counts(self):
        for key, value in (("limit", 50), ("lm_eval_version", "other"), ("apply_chat_template", False)):
            after = evaluation(1, 0.5, "run")
            after[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_evaluations([evaluation(1, 0.4)], [after])
        after = evaluation(1, 0.5, "run")
        after["tasks"]["gsm8k"]["n"] = 99
        with self.assertRaises(ValueError):
            compare_evaluations([evaluation(1, 0.4)], [after])

    def test_accepts_float_subclass_scores(self):
        class Score(float):
            pass

        result = compare_evaluations(
            [evaluation(1, Score(0.4))],
            [evaluation(1, Score(0.5), "run")],
        )
        metric = result["tasks"]["gsm8k"]["metrics"]["exact_match,strict-match"]
        self.assertEqual(metric["per_seed"][0]["baseline"], 0.4)
        self.assertAlmostEqual(metric["delta_mean"], 0.1)

    def test_rejects_nonfinite_and_missing_metrics(self):
        for value in (float("nan"), float("inf"), None, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compare_evaluations([evaluation(1, 0.4)], [evaluation(1, value, "run")])
        after = evaluation(1, 0.5, "run")
        after["tasks"]["gsm8k"]["metrics"] = {}
        with self.assertRaises(ValueError):
            compare_evaluations([evaluation(1, 0.4)], [after])

    def test_fingerprints_match_within_seed_not_across_seeds(self):
        before = [evaluation(seed, 0.4) for seed in (1, 2)]
        after = [evaluation(seed, 0.5, "run") for seed in (1, 2)]
        for pair in zip(before, after, strict=True):
            for row in pair:
                row["sample_fingerprints"] = {"gsm8k": f"prompt-hash-seed-{row['seed']}"}
        self.assertEqual(compare_evaluations(before, after)["repeats"], 2)
        after[1]["sample_fingerprints"] = {"gsm8k": "different-prompt"}
        with self.assertRaisesRegex(ValueError, "sample_fingerprints"):
            compare_evaluations(before, after)
        del after[1]["sample_fingerprints"]
        with self.assertRaisesRegex(ValueError, "one-sided"):
            compare_evaluations(before, after)

    def test_optional_revisions_require_equal_values_and_presence(self):
        for key in ("model_revision", "tokenizer", "tokenizer_revision"):
            before, after = evaluation(1, 0.4), evaluation(1, 0.5, "run")
            before[key] = "pinned"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare_evaluations([before], [after])
            after[key] = "different"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare_evaluations([before], [after])
            after[key] = "pinned"
            self.assertEqual(compare_evaluations([before], [after])["settings"][key], "pinned")


class BaselineCacheKeyTests(unittest.TestCase):
    def test_key_changes_with_any_setting_or_evaluator_file_and_ignores_order(self):
        settings = {"model": "org/m", "model_revision": "a" * 40, "tasks": ["gsm8k"], "limit": 0, "seed": 1}
        files = {"release_app.py": b"v1", "tasks/x.yaml": b"t"}
        key = baseline_cache_key(settings, files)
        self.assertEqual(key, baseline_cache_key(dict(reversed(settings.items())), dict(reversed(files.items()))))
        for changed in ({**settings, "seed": 2}, {**settings, "model_revision": "b" * 40},
                        {**settings, "tasks": ["gsm8k", "ifeval"]}):
            self.assertNotEqual(key, baseline_cache_key(changed, files))
        self.assertNotEqual(key, baseline_cache_key(settings, {**files, "release_app.py": b"v2"}))


class HeldoutLossTests(unittest.TestCase):
    def test_step_zero_is_base_and_last_evaluation_is_trained(self):
        history = [{"step": 0, "eval_loss": 1.5}, {"step": 1, "loss": 1.4},
                   {"step": 5, "eval_loss": 1.2}, {"step": 10, "eval_loss": 1.1}]
        result = heldout_loss(history, 10)
        self.assertEqual((result["base"], result["trained"], result["last_step"]), (1.5, 1.1, 10))
        self.assertAlmostEqual(result["delta"], -0.4)

    def test_no_evaluation_is_none_and_no_base_or_no_trained_value_raises(self):
        self.assertIsNone(heldout_loss([{"step": 1, "loss": 1.0}], 1))
        with self.assertRaisesRegex(ValueError, "eval_on_start"):
            heldout_loss([{"step": 5, "eval_loss": 1.0}], 5)
        with self.assertRaisesRegex(ValueError, "only at step 0"):
            heldout_loss([{"step": 0, "eval_loss": 1.0}], 5)


CATALOG = {
    "entries": [
        {"id": "gsm8k_test", "eval": [{"benchmark": "gsm8k", "tool": "lm-eval"}]},
        {"id": "math500", "eval": [{"benchmark": "math_500", "tool": "slm-benchmark"}]},
        {"id": "mmlu_guard", "eval": [{"benchmark": "mmlu", "tool": "lm-eval"}]},
    ],
    "domains": {
        "math": {"eval_benchmarks": [
            {"ref": "gsm8k_test", "role": "primary"},
            {"ref": "math500", "role": "secondary"},
            {"ref": "mmlu_guard", "role": "guard"},
        ]},
        "unmapped": {"eval_benchmarks": [{"ref": "math500", "role": "primary"}]},
    },
}
BENCHMARKS = {"gsm8k": {"metric": "exact_match,strict-match"}, "math_500": {"task": None}}


@patch("posttrain.experiments.load_benchmarks", return_value=BENCHMARKS)
@patch("posttrain.experiments.load_catalog", return_value=CATALOG)
class SpecificationTests(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval.yaml"
            path.write_text(text)
            return load_eval_spec(path)

    def test_defaults(self, *_):
        spec = self.load("name: math\ndomain: math\ntasks: [gsm8k]\nseeds: [1, 2, 3]\n")
        self.assertEqual(spec["limit"], 0)
        self.assertEqual(spec["limits"], {"gsm8k": 0})
        self.assertEqual(spec["batch_size"], "auto")
        self.assertEqual(spec["tasks"], ["gsm8k"])

    def test_scalar_limit_applies_to_every_task(self, *_):
        spec = self.load("name: math\ndomain: math\ntasks: [gsm8k]\nseeds: [1]\nlimit: 50\n")
        self.assertEqual(spec["limits"], {"gsm8k": 50})
        self.assertEqual(spec["limit"], 50)

    def test_limits_map_must_name_every_task(self, *_):
        base = "name: m\ndomain: math\ntasks: [gsm8k, mmlu]\nseeds: [1]\n"
        with self.assertRaisesRegex(ValueError, "missing"):
            self.load(base + "limits:\n  gsm8k: 10\n")
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.load(base + "limits:\n  gsm8k: 10\n  mmlu: 20\n  extra: 1\n")
        spec = self.load(base + "limits:\n  gsm8k: 10\n  mmlu: 0\n")
        self.assertEqual(spec["limits"], {"gsm8k": 10, "mmlu": 0})
        self.assertEqual(spec["limit"], 10)

    def test_summary_limit_is_zero_only_when_every_task_is_uncapped(self, *_):
        self.assertEqual(summary_limit({"a": 0, "b": 0}), 0)
        self.assertEqual(summary_limit({"a": 50, "b": 0}), 50)
        self.assertEqual(summary_limit({"a": 50, "b": 200}), 200)
        self.assertEqual(resolve_task_limits(["a", "b"], 5), {"a": 5, "b": 5})

    def test_rejects_typo_boolean_seed_and_duplicate_seed(self, *_):
        valid = "name: math\ndomain: math\ntasks: [gsm8k]\nseeds: [1]\n"
        for text in (
            valid + "limti: 50\n", valid.replace("[1]", "[true]"),
            valid.replace("[1]", "[1, 1]"), valid + "limit: -1\n",
            valid.replace("domain: math\n", ""), valid + "roles: [primary]\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.load(text)

    def test_tasks_come_from_the_domain_catalog_and_skip_unmapped(self, *_):
        with self.assertLogs("posttrain.experiments", "WARNING") as logs:
            spec = self.load("name: m\ndomain: math\nseeds: [1]\n")
        self.assertEqual(spec["tasks"], ["gsm8k", "mmlu"])
        self.assertIn("math_500", "".join(logs.output))
        spec = self.load("name: m\ndomain: math\nroles: [guard]\nseeds: [1]\n")
        self.assertEqual(spec["tasks"], ["mmlu"])

    def test_refuses_tasks_without_the_primary_benchmark(self, *_):
        with self.assertRaisesRegex(ValueError, "primary tasks \\['gsm8k'\\]"):
            self.load("name: m\ndomain: math\ntasks: [mmlu]\nseeds: [1]\n")

    def test_refuses_unknown_domain_and_unmapped_primary(self, *_):
        with self.assertRaisesRegex(ValueError, "unknown catalog domain"):
            self.load("name: m\ndomain: nope\nseeds: [1]\n")
        with self.assertRaisesRegex(ValueError, "primary benchmark has no lm-eval task"):
            self.load("name: m\ndomain: unmapped\nseeds: [1]\n")

    def test_roles_without_a_task_is_refused(self, *_):
        with self.assertRaisesRegex(ValueError, "no lm-eval task for roles"):
            self.load("name: m\ndomain: math\nroles: [secondary]\nseeds: [1]\n")

    def test_chat_tasks_group_template_flags(self, *_):
        self.assertEqual(
            resolve_task_chat(["a", "b"], True, None),
            {"a": True, "b": True},
        )
        self.assertEqual(
            resolve_task_chat(["a", "b", "c"], True, ["a", "c"]),
            {"a": True, "b": False, "c": True},
        )
        with self.assertRaisesRegex(ValueError, "unknown"):
            resolve_task_chat(["a"], True, ["b"])
        with self.assertRaisesRegex(ValueError, "unique"):
            resolve_task_chat(["a", "b"], True, ["a", "a"])
        spec = self.load(
            "name: m\ndomain: math\ntasks: [gsm8k, mmlu]\nseeds: [1]\n"
            "chat_tasks: [gsm8k]\napply_chat_template: true\n"
        )
        self.assertEqual(spec["chat_tasks"], ["gsm8k"])
        self.assertEqual(spec["task_chat"], {"gsm8k": True, "mmlu": False})
        self.assertTrue(spec["apply_chat_template"])
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.load(
                "name: m\ndomain: math\ntasks: [gsm8k]\nseeds: [1]\nchat_tasks: [nope]\n"
            )


if __name__ == "__main__":
    unittest.main()
