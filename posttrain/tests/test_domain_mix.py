"""Multi-domain preparation preserves source coverage and frozen split membership."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "small_train"))

import data  # noqa: E402
import domain_mix  # noqa: E402
import local_run  # noqa: E402
import train_core  # noqa: E402


def example(prompt, source=""):
    return {"source": source, "messages": [{"role": "user", "content": prompt},
                                            {"role": "assistant", "content": "answer"}]}


class DomainMixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.domains = ["finance", "customer_support"]
        self.sources = domain_mix.resolve_sources(self.domains)

    def loaded(self, source, n_train, n_eval, **kwargs):
        train = [example(f"{source.entry_id} train {i}") for i in range(n_train)]
        heldout = [example(f"{source.entry_id} eval {i}") for i in range(n_eval)]
        return train, heldout, {"source": source.describe(), "train": len(train), "eval": len(heldout)}

    def build(self, directory="mix", loader=None):
        with patch.object(data, "load_rows", side_effect=loader or self.loaded):
            return domain_mix.build(self.domains, self.sources, self.directory / directory, 7, 5, seed=3)

    def test_bitext_uses_catalog_column_mapping(self):
        source = data.sources_by_ids(["customer_support_bitext"])[0]
        converted = data.make_converter(source)({"instruction": "Where is my order?", "response": "Please send its ID."})
        self.assertEqual(converted["messages"], [{"role": "user", "content": "Where is my order?"},
                                                {"role": "assistant", "content": "Please send its ID."}])
        changed = copy.deepcopy(source)
        changed.convert_spec["assistant"] = "other"
        self.assertNotEqual(data._slice_path(source, 10, 0, 100), data._slice_path(changed, 10, 0, 100))
        changed = copy.deepcopy(source)
        changed.revision = "other"
        self.assertNotEqual(data._slice_path(source, 10, 0, 100), data._slice_path(changed, 10, 0, 100))

    def test_repeated_domains_do_not_duplicate_sources(self):
        self.assertEqual(domain_mix.resolve_sources(self.domains * 2), self.sources)
        with self.assertRaises(SystemExit):
            domain_mix.resolve_sources(["unknown-domain"])

    def test_roundtrip_is_deterministic_balanced_and_disjoint(self):
        meta = self.build()
        self.build("repeat")
        for name in ("train.jsonl", "eval.jsonl", "manifest.json"):
            self.assertEqual((self.directory / "mix" / name).read_bytes(),
                             (self.directory / "repeat" / name).read_bytes())
        with patch.object(data, "load_rows", side_effect=AssertionError("download on reload")):
            train, heldout, _ = domain_mix.load(self.directory / "mix")
        self.assertEqual((len(train), len(heldout)), (7, 5))
        for split, budget in (("train", 7), ("eval", 5)):
            share, remainder = divmod(budget, len(self.sources))
            expected = {s.entry_id: share + (i < remainder) for i, s in enumerate(self.sources)}
            self.assertEqual(meta["counts"][split], expected)
        self.assertEqual({row["domain"] for row in train}, set(self.domains))
        self.assertFalse({domain_mix.prompt_key(row) for row in train}
                         & {domain_mix.prompt_key(row) for row in heldout})

    def test_eval_wins_cross_source_prompt_collision(self):
        def loaded(source, *args, **kwargs):
            train, heldout, stat = self.loaded(source, *args, **kwargs)
            if source == self.sources[0]:
                train[0] = example("  SHARED   question ")
            elif source == self.sources[1]:
                heldout[0] = example("shared question")
            return train, heldout, stat

        meta = self.build(loader=loaded)
        self.assertEqual(meta["duplicates_removed"], {"eval": 0, "train": 1})
        domain_mix.load(self.directory / "mix")

    def test_failed_or_empty_source_cannot_silently_disappear(self):
        with self.assertRaisesRegex(RuntimeError, "network failed"):
            self.build(loader=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("network failed")))
        with self.assertRaisesRegex(ValueError, "no unique rows"):
            self.build(loader=lambda source, *a, **k: ([], [], {"source": source.describe()}))
        self.assertFalse((self.directory / "mix").exists())

    def test_rejects_small_budgets_and_nonempty_output(self):
        with self.assertRaisesRegex(ValueError, "at least one row"):
            domain_mix.build(self.domains, self.sources, self.directory / "mix", 1, 2)
        self.build()
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.build()

    def test_tampered_split_is_rejected(self):
        self.build()
        with (self.directory / "mix" / "train.jsonl").open("a") as handle:
            handle.write(json.dumps(example("changed")) + "\n")
        with self.assertRaisesRegex(ValueError, "differs from its manifest"):
            domain_mix.load(self.directory / "mix")

    def test_prepare_only_has_no_gpu_or_model_path(self):
        with patch.object(data, "load_rows", side_effect=self.loaded), \
             patch.object(local_run, "_run_cells", side_effect=AssertionError("model/GPU used")):
            code = local_run.main(["train", "--domains-multiple", "finance,customer_support",
                                   "--train-limit", "7", "--heldout-limit", "5", "--prepare-only",
                                   "--dataset-output", str(self.directory / "mix")])
        self.assertEqual(code, 0)
        domain_mix.load(self.directory / "mix")

    def test_dataset_reuse_keeps_split_and_provenance(self):
        self.build()
        with patch.object(local_run, "_run_cells", return_value=[{"status": "ok"}]) as run, \
             patch.object(data, "load_rows", side_effect=AssertionError("re-split")):
            local_run.main(["train", "--dataset-dir", str(self.directory / "mix"),
                            "--train-limit", "99", "--report-to", "none"])
        cfg = run.call_args.args[0][0]
        self.assertEqual(cfg["domains_multiple"], self.domains)
        sources, _, _ = train_core.resolve_cell(cfg)
        self.assertEqual(sources, self.sources)

    def test_conflicting_targets_are_rejected(self):
        with self.assertRaisesRegex(SystemExit, "cannot be combined"):
            local_run.main(["train", "--domains-multiple", "finance,customer_support", "--domain", "math"])

    def test_benchmarks_use_every_requested_domain(self):
        def tasks(domain, sources, tasks=(), extra=()):
            return ([domain] if domain else ["inferred"]), []

        cfg = {"sources": [source.entry_id for source in self.sources], "domains_multiple": self.domains}
        with patch.object(data, "cell_tasks", side_effect=tasks):
            _, _, found = train_core.resolve_cell(cfg)
        self.assertEqual(found, self.domains)

    def test_pinned_sources_do_not_reuse_unverified_offline_slices(self):
        source = data.Source("pinned", "org/example", revision="abc")
        with patch.object(data, "slices_dir", side_effect=AssertionError("unverified slice read")):
            self.assertIsNone(data._offline_slice(source, 5))

    def test_tokenization_cannot_drop_a_domain_silently(self):
        self.build()
        cfg = {"mode": "qlora", "student": "qwen2.5-0.5b", "seed": 0,
               "sources": [source.entry_id for source in self.sources],
               "domains_multiple": self.domains, "dataset_dir": str(self.directory / "mix"),
               "n_train": 7, "n_eval": 5, "max_length": 384, "skip_lm_eval": True,
               "run_id": "example"}
        support = self.sources[1].entry_id
        encoded = ([{"input_ids": [1], "labels": [1]}], {"sources": {support: 1}})
        with patch.object(data, "check_overlap", return_value={}), \
             patch.object(train_core, "load_tokenizer", return_value=type("Tokenizer", (), {})()), \
             patch.object(train_core, "encode_all", return_value=encoded), \
             patch.object(train_core, "load_model", side_effect=AssertionError("model loaded")), \
             self.assertRaisesRegex(RuntimeError, "finance_nemotron"):
            train_core._run(cfg, self.directory, {}, {})

    def test_saved_dataset_rejects_an_output_destination(self):
        with self.assertRaisesRegex(SystemExit, "cannot be combined"):
            local_run.main(["train", "--dataset-dir", "unused", "--dataset-output", "unused"])


if __name__ == "__main__":
    unittest.main()
