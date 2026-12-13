"""Incomplete benchmark coverage must not be reported as a clean synthetic dataset."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrain.synth.decontam import (
    DOMAIN_BENCHMARKS,
    EvalCorpus,
    annotate_decontam,
    build_eval_corpus,
    check_question_contamination,
    load_hub_benchmark_texts,
    near_duplicate_ids,
)


class CorpusCoverageTests(unittest.TestCase):
    def test_cybermetric_reads_question_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "CyberMetric-2000-v1.json"
            path.write_text(json.dumps({
                "questions": [{"question": "When should passwords change?", "solution": "A"}],
            }))
            spec = {"hf_dataset": "tihanyin/CyberMetric", "config": "CyberMetric-2000-v1"}
            with patch("huggingface_hub.hf_hub_download", return_value=str(path)):
                texts = load_hub_benchmark_texts("cybermetric_2000", spec)
        self.assertEqual(texts, ["When should passwords change?"])

    def test_partial_schema_loss_cannot_be_certified(self):
        rows = [
            {"question": "Which of the listed forces is acting on the body?"},
            {"question": "", "answer": "A long reference answer must never be treated as a question."},
        ]
        with (
            patch.dict(DOMAIN_BENCHMARKS, {"demo": ("bench",)}),
            patch("datasets.load_dataset", return_value=rows),
            self.assertRaisesRegex(RuntimeError, "bench row 1 has no readable prompt"),
        ):
            build_eval_corpus("demo", benches={"bench": {"hf_dataset": "example/demo"}})

    def test_revision_and_coverage_include_short_prompts(self):
        question = "Which of the listed forces is acting on the body?"
        rows = [
            {"prompt": [{"role": "user", "content": question}], "answer": "irrelevant"},
            {"question": "Why?"},
        ]
        spec = {"hf_dataset": "example/demo", "revision": "a" * 40}
        with (
            patch.dict(DOMAIN_BENCHMARKS, {"demo": ("bench",)}),
            patch("datasets.load_dataset", return_value=rows) as load,
        ):
            corpus = build_eval_corpus("demo", benches={"bench": spec})
        load.assert_called_once_with("example/demo", split="test", streaming=True, revision=spec["revision"])
        _, stats = annotate_decontam([], corpus)
        self.assertEqual(stats["benchmark_coverage"]["bench"], {
            "revision": spec["revision"], "matched": 2, "indexed": 1, "too_short": 1,
            "sha256": hashlib.sha256(b"which of the listed forces is acting on the body\nwhy\n").hexdigest(),
        })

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
