"""Incomplete benchmark coverage must not be reported as a clean synthetic dataset."""

import unittest
from unittest.mock import patch

from posttrain.synth.decontam import (
    DOMAIN_BENCHMARKS,
    EvalCorpus,
    build_eval_corpus,
    check_question_contamination,
    near_duplicate_ids,
)


class CorpusCoverageTests(unittest.TestCase):
    def test_missing_failed_and_empty_benchmarks_fail_loud(self):
        benches = {bid: {"hf_dataset": "example/bench"} for bid in DOMAIN_BENCHMARKS["physics"]}
        with self.assertRaisesRegex(ValueError, "metadata"):
            build_eval_corpus("physics", benches={})
        for result in [[], RuntimeError("network unavailable")]:
            kwargs = {"side_effect": result} if isinstance(result, Exception) else {"return_value": result}
            with (
                patch("posttrain.synth.decontam.load_hub_benchmark_texts", **kwargs),
                self.assertRaisesRegex(RuntimeError, "required decontamination benchmark"),
            ):
                build_eval_corpus("physics", benches=benches)

    def test_capped_and_unverified_corpora_never_certify_clean(self):
        benches = {bid: {"hf_dataset": "example/bench"} for bid in DOMAIN_BENCHMARKS["physics"]}
        with patch("posttrain.synth.decontam.load_hub_benchmark_texts", return_value=[" ".join(f"benchmark{i}" for i in range(20))]):
            corpus = build_eval_corpus("physics", benches=benches, max_per_benchmark=1)
        for value in [corpus, EvalCorpus()]:
            self.assertFalse(check_question_contamination("An unrelated question.", value)["ok"])

    def test_unknown_domain_and_empty_fixtures_are_refused(self):
        with self.assertRaisesRegex(ValueError, "no required"):
            build_eval_corpus("unknown-domain")
        with self.assertRaisesRegex(ValueError, "no indexable"):
            build_eval_corpus("physics", injected=[])

    def test_duplicate_detection_ignores_equation_wrappers(self):
        self.assertEqual(near_duplicate_ids([
            {"id": "a", "question": "The force is {eq}F = ma{/eq}. Find acceleration."},
            {"id": "b", "question": "The force is F = ma. Find acceleration."},
        ]), {"b"})


if __name__ == "__main__":
    unittest.main()
