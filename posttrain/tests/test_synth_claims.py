"""Claim extraction and seed-span entailment for grounded answers."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from posttrain.synth.claims import (
    claim_supported,
    claim_supported_by_span,
    extract_claims,
    verify_claims,
    verify_claims_against_span,
)


class ClaimExtractionTests(unittest.TestCase):
    def test_quoted_answer_searches_only_the_claim(self):
        client = Mock()
        client.search_pages.return_value = [
            SimpleNamespace(
                markdown="L'assuré doit payer la prime.",
                url="https://legifrance.gouv.fr/example",
                sha256="source-hash",
            )
        ]
        result = verify_claims(
            assistant="« L'assuré doit payer la prime. »",
            search_client=client,
            domains=["legifrance.gouv.fr"],
        )
        self.assertTrue(result["ok"])
        client.search_pages.assert_called_once_with(
            "« L'assuré doit payer la prime.",
            max_results=3,
            domains=["legifrance.gouv.fr"],
        )
        self.assertEqual(len(result["claims"]), 1)

    def test_punctuation_only_answer_still_fails_without_search(self):
        client = Mock()
        result = verify_claims(
            assistant="» … —", search_client=client, domains=[]
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["detail"], "no_claims_extracted")
        client.search_pages.assert_not_called()

    def test_numeric_claim_is_not_discarded(self):
        self.assertEqual(extract_claims("2."), ["2."])


class SpanEntailmentTests(unittest.TestCase):
    def test_claim_taken_from_span_passes(self):
        span = "La franchise s'élève à 150 euros par sinistre."
        self.assertTrue(
            claim_supported_by_span(
                "La franchise s'élève à 150 euros par sinistre.",
                span,
            )
        )
        result = verify_claims_against_span(
            assistant="D'après WEB-1: La franchise s'élève à 150 euros par sinistre.",
            support_span=span,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["method"], "span_claim_support")

    def test_number_absent_from_span_fails(self):
        span = "La franchise s'élève à 150 euros par sinistre."
        self.assertFalse(
            claim_supported_by_span(
                "La franchise s'élève à 999 euros par sinistre.",
                span,
            )
        )
        result = verify_claims_against_span(
            assistant="La franchise s'élève à 999 euros par sinistre.",
            support_span=span,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["detail"], "unsupported_claim")

    def test_overlap_with_a_different_page_is_not_enough(self):
        # Lexical overlap on another page would pass claim_supported; span check refuses.
        claim = "La franchise s'élève à 150 euros."
        other = SimpleNamespace(
            markdown="La franchise s'élève à 150 euros dans un autre texte.",
            url="https://example.com/other",
            sha256="other",
        )
        ok_page, _, _ = claim_supported(claim, [other])
        self.assertTrue(ok_page)
        self.assertFalse(
            claim_supported_by_span(claim, "Le contrat couvre l'incendie uniquement.")
        )


if __name__ == "__main__":
    unittest.main()
