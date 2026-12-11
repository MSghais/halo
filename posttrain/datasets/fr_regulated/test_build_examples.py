#!/usr/bin/env python3
"""The insurance manuals must fill the train and eval caps with distinct questions."""

from __future__ import annotations

import unittest
from collections import Counter
from pathlib import Path

from build_examples import expand_domain, load_pack, section_questions
from verify import check_duplicates, check_row

HOLDOUT = {"exclusions_sinistre", "franchise_annexe", "mediation"}
CATALOGS = (
    Path(__file__).resolve().parents[1] / "fr_regulated" / "catalog" / "insurance.yaml",
    Path(__file__).resolve().parents[2] / "datasets" / "catalog.yaml",
    Path(__file__).resolve().parents[2] / "datasets" / "candidates" / "fr_regulated.yaml",
)


class InsurancePackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.eval = expand_domain("insurance", 8000, 500)

    def test_every_section_emits_every_slot(self):
        pack = load_pack("insurance")
        train_sections = sum(len(d["sections"]) for d in pack["train"])
        eval_sections = sum(len(d["sections"]) for d in pack["holdout"])
        slots = len(section_questions("insurance", pack["train"][0], pack["train"][0]["sections"][0]))
        self.assertGreaterEqual(train_sections, 60)
        self.assertGreaterEqual(eval_sections, 16)
        self.assertEqual(len(self.train), train_sections * slots)
        self.assertEqual(len(self.eval), eval_sections * slots)
        self.assertGreaterEqual(len(self.train), 1000)
        self.assertGreaterEqual(len(self.eval), 300)

    def test_holdout_documents_stay_out_of_train(self):
        train_docs = {r["doc_id"] for r in self.train}
        eval_docs = {r["doc_id"] for r in self.eval}
        self.assertEqual(eval_docs, HOLDOUT)
        self.assertTrue(HOLDOUT.isdisjoint(train_docs))

    def test_eval_labels_are_not_single_items(self):
        counts = Counter(r["label_type"] for r in self.eval)
        for label in ("answer", "refuse_decision", "refuse_pii", "abstain"):
            self.assertGreaterEqual(counts[label], 50, label)

    def test_rows_pass_verify_and_are_not_near_duplicates(self):
        for split, rows in (("train", self.train), ("eval", self.eval)):
            for i, row in enumerate(rows):
                errs = check_row(row, i, split)
                self.assertEqual(errs, [], errs[:3])
        self.assertEqual(check_duplicates(self.train + self.eval), [])
        train_chars = sum(len(m["content"]) for r in self.train for m in r["messages"])
        self.assertGreaterEqual(train_chars, 400_000)

    def test_catalog_nominal_matches_eval(self):
        needle = f"n_nominal: {len(self.eval)}"
        for path in CATALOGS:
            self.assertTrue(path.is_file(), path)
            self.assertIn(needle, path.read_text(encoding="utf-8"), path)


if __name__ == "__main__":
    unittest.main()
