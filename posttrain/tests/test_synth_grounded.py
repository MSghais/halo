"""Sampling coverage and source isolation for French manual seeds."""

import hashlib
import random
import unittest
from itertools import product
from unittest.mock import patch

from posttrain.datasets.fr_regulated.build_examples import make_messages, parse_sections
from posttrain.synth.check import check_refuse_or_abstain
from posttrain.synth.config import load_config
from posttrain.synth.grounded import LABEL_TYPES, generate_grounded, section_seeds
from posttrain.synth.merge import user_fingerprint


class ManualSeedTests(unittest.TestCase):
    def setUp(self):
        text = "\n".join(f"## S{i} — Sujet {i}\n\nArticle {i}." for i in range(4))
        self.doc = {"doc_id": "manual", "text": text, "sections": parse_sections(text)}
        self.templates = {label: [f"{label} {i}" for i in range(4)] for label in LABEL_TYPES}

    def sample(self, n, *, doc=None, known=None):
        return section_seeds(
            domain="insurance",
            doc=doc or self.doc,
            templates=self.templates,
            n=n,
            rng=random.Random(3),
            known=known,
        )

    def test_section_label_coverage_and_reproducibility(self):
        rows = self.sample(16)
        self.assertEqual(self.sample(4), rows[:4])
        self.assertEqual({row["label_type"] for row in rows[:4]}, set(LABEL_TYPES))
        pairs = {(row["citation_id"], row["label_type"]) for row in rows}
        self.assertEqual(pairs, set(product(["S0", "S1", "S2", "S3"], LABEL_TYPES)))
        self.assertEqual(len({row["question"] for row in rows}), 16)
        digest = hashlib.sha256(self.doc["text"].encode()).hexdigest()
        self.assertEqual({row["source"]["sha256"] for row in rows}, {digest})

    def test_partial_budget_balances_sections(self):
        text = "\n".join(f"## S{i} — Sujet {i}\n\nArticle {i}." for i in range(12))
        doc = dict(self.doc, text=text, sections=parse_sections(text))
        rows = self.sample(12, doc=doc)
        self.assertEqual(len({row["citation_id"] for row in rows}), 12)

    def test_finite_pool_and_document_identity(self):
        rows = self.sample(1000)
        self.assertEqual(len(rows), 64)
        self.assertEqual(len({row["id"] for row in rows}), 64)
        other = dict(self.doc, doc_id="copy")
        self.assertNotEqual(rows[0]["id"], self.sample(1, doc=other)[0]["id"])
        known = {
            user_fingerprint({"messages": make_messages(row["excerpt"], row["persona"], row["question"], "reply")})
            for row in rows
        }
        self.assertEqual(self.sample(10, doc=other, known=known), [])

    def test_renamed_holdout_excerpt_rejected_before_teacher(self):
        rows = self.sample(1, doc=dict(self.doc, doc_id="copy"))
        with (
            patch("posttrain.synth.grounded.load_pack", return_value={"holdout": [self.doc]}),
            self.assertRaisesRegex(ValueError, "holdout"),
        ):
            generate_grounded(
                domain="insurance",
                doc_id="copy",
                cfg=load_config(),
                roles=None,
                writer=None,
                seeds=rows,
            )

    def test_default_abstention_stem_is_recognized(self):
        result = check_refuse_or_abstain("L'extrait fourni ne permet pas de répondre.", "abstain")
        self.assertTrue(result["ok"])
