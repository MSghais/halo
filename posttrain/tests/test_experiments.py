"""Matched comparisons must retain repeats and reject incomparable evaluations."""

import tempfile
import unittest
from pathlib import Path

from posttrain.experiments import compare_evaluations, lm_eval_model_name, load_eval_spec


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
    def test_mistral3_composite_is_not_scored_as_a_causal_lm(self):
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


class SpecificationTests(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval.yaml"
            path.write_text(text)
            return load_eval_spec(path)

    def test_defaults(self):
        spec = self.load("name: math\ntasks: [gsm8k]\nseeds: [1, 2, 3]\n")
        self.assertEqual(spec["limit"], 0)
        self.assertEqual(spec["batch_size"], "auto")

    def test_rejects_typo_boolean_seed_and_duplicate_seed(self):
        valid = "name: math\ntasks: [gsm8k]\nseeds: [1]\n"
        for text in (
            valid + "limti: 50\n", valid.replace("[1]", "[true]"),
            valid.replace("[1]", "[1, 1]"), valid + "limit: -1\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.load(text)


if __name__ == "__main__":
    unittest.main()
