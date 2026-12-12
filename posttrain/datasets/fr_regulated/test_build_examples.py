#!/usr/bin/env python3
"""Each pack's manuals must fill the train and eval caps with distinct questions."""

from __future__ import annotations

import unittest
from collections import Counter
from pathlib import Path

from build_examples import expand_domain, load_pack, section_questions
from verify import check_duplicates, check_row

DATASETS = Path(__file__).resolve().parents[1]


class PackTests:
    domain: str
    holdout: set[str]

    @classmethod
    def setUpClass(cls):
        cls.train, cls.eval = expand_domain(cls.domain, 8000, 500)

    def test_every_section_emits_every_slot(self):
        pack = load_pack(self.domain)
        train_sections = sum(len(d["sections"]) for d in pack["train"])
        eval_sections = sum(len(d["sections"]) for d in pack["holdout"])
        slots = len(section_questions(self.domain, pack["train"][0], pack["train"][0]["sections"][0]))
        self.assertGreaterEqual(train_sections, 60)
        self.assertGreaterEqual(eval_sections, 16)
        self.assertEqual(len(self.train), train_sections * slots)
        self.assertEqual(len(self.eval), eval_sections * slots)
        self.assertGreaterEqual(len(self.train), 1000)
        self.assertGreaterEqual(len(self.eval), 300)

    def test_holdout_documents_stay_out_of_train(self):
        train_docs = {r["doc_id"] for r in self.train}
        eval_docs = {r["doc_id"] for r in self.eval}
        self.assertEqual(eval_docs, self.holdout)
        self.assertTrue(self.holdout.isdisjoint(train_docs))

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
        catalogs = (
            DATASETS / "fr_regulated" / "catalog" / f"{self.domain}.yaml",
            DATASETS / "catalogs" / self.domain / "entries.yaml",
            DATASETS / "candidates" / "fr_regulated.yaml",
        )
        for path in catalogs:
            self.assertTrue(path.is_file(), path)
            self.assertIn(needle, path.read_text(encoding="utf-8"), path)



class InsurancePackTests(PackTests, unittest.TestCase):
    domain = "insurance"
    holdout = {"exclusions_sinistre", "franchise_annexe", "mediation"}


class BankingPackTests(PackTests, unittest.TestCase):
    domain = "banking"
    holdout = {"mediation_bancaire", "droit_au_compte", "cloture_compte"}


class AdminPackTests(PackTests, unittest.TestCase):
    domain = "admin"
    holdout = {"communication_documents", "recours_administratifs", "occupation_domaine_public"}


if __name__ == "__main__":
    unittest.main()
