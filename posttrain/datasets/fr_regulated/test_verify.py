#!/usr/bin/env python3
"""Unit tests for fr_regulated.verify (slim schema v2)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from verify import check_row, find_pii, verify_files


def _ok_row(**overrides):
    excerpt = (
        "## AURORA-CG-§2 — Garantie incendie\n\n"
        "Sont garantis les dommages matériels causés par incendie. "
        "La franchise incendie est de 250 euros."
    )
    span = "La franchise incendie est de 250 euros."
    question = "Selon AURORA-CG-§2, quelle est la franchise incendie ?"
    answer = f"D'après AURORA-CG-§2: {span}"
    persona = "gestionnaire_sinistres"
    row = {
        "id": "ins-tr-0001",
        "domain": "insurance",
        "split": "train",
        "doc_id": "conditions_generales",
        "label_type": "answer",
        "persona": persona,
        "citation_ids": ["AURORA-CG-§2"],
        "support_span": span,
        "messages": [
            {
                "role": "user",
                "content": f"Document:\n{excerpt}\n\nQuestion ({persona}): {question}",
            },
            {"role": "assistant", "content": answer},
        ],
    }
    row.update(overrides)
    return row


class VerifyTests(unittest.TestCase):
    def test_ok_row(self):
        self.assertEqual(check_row(_ok_row(), 0, "t"), [])

    def test_rejects_legacy_fields(self):
        row = _ok_row(excerpt="should not be here")
        errs = check_row(row, 0, "t")
        self.assertTrue(any("legacy field" in e for e in errs))

    def test_missing_citation(self):
        row = _ok_row(citation_ids=["MISSING-§1"])
        errs = check_row(row, 0, "t")
        self.assertTrue(any("not found in excerpt" in e for e in errs))

    def test_span_not_in_excerpt(self):
        row = _ok_row(support_span="texte inventé")
        errs = check_row(row, 0, "t")
        self.assertTrue(any("support_span" in e for e in errs))

    def test_pii_email(self):
        self.assertIn("email", find_pii("contacter jean.dupont@example.com demain"))

    def test_pii_blocks_row(self):
        row = _ok_row()
        row["messages"][-1]["content"] = "Écrire à agent@aurora.example (AURORA-CG-§2)"
        errs = check_row(row, 0, "t")
        self.assertTrue(any("PII" in e for e in errs))

    def test_holdout_overlap_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            ev = root / "eval.jsonl"
            a = _ok_row(id="a", split="train", doc_id="shared")
            b = _ok_row(id="b", split="eval", doc_id="shared")
            train.write_text(json.dumps(a, ensure_ascii=False) + "\n", encoding="utf-8")
            ev.write_text(json.dumps(b, ensure_ascii=False) + "\n", encoding="utf-8")
            code = verify_files(
                [train, ev],
                train_path=train,
                eval_path=ev,
                skip_dedup=True,
            )
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
