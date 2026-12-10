"""Claim extraction must not send quotation delimiters to web search."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from posttrain.synth.claims import extract_claims, verify_claims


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


if __name__ == "__main__":
    unittest.main()
