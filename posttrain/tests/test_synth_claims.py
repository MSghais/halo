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

    def test_quantities_use_exact_values_units_and_comparators(self):
        for claim, span in (
            ("Le délai est de cinq jours.", "Le délai est de quinze jours."),
            ("Le délai est de 5 jours.", "Le délai est de 15 jours."),
            ("Le délai est de 15 mois.", "Le délai est de 15 jours."),
            ("15 jours ouvrés", "15 jours calendaires"),
            ("La franchise est de 15 %.", "La franchise est de 15 euros."),
            ("Plus de 15 jours", "Moins de 15 jours"),
            ("Au moins 15 jours", "Au plus 15 jours"),
            ("La prime baisse de 5 %.", "La prime baisse de 5,2 %."),
            ("Le vol est couvert.", "Le vol n'est pas couvert."),
            ("Le vol n’est pas couvert.", "Le vol est couvert."),
            ("Le vol est couvert.", "Le vol est couvert sauf la nuit."),
            ("Délai de 5 jours.", "Délai de 12 jours. Franchise de 5 euros."),
        ):
            with self.subTest(claim=claim, span=span):
                self.assertFalse(claim_supported_by_span(claim, span))

    def test_equivalent_french_amounts(self):
        self.assertTrue(
            claim_supported_by_span(
                "D’après REF-§1: Franchise de 1\u202f500,50 €.",
                "Franchise de 1500.5 euros.",
            )
        )

    def test_late_claim_and_refusal_keywords_cannot_hide_unsupported_amount(self):
        span = "Le contrat protège les données personnelles."
        result = verify_claims_against_span(
            assistant=(span + " ") * 4 + "Les données personnelles valent 123 €.",
            support_span=span,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["claims"]), 5)
        self.assertFalse(result["claims"][-1]["ok"])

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
