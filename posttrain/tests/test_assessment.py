"""Contract tests for the paired NIST assessment generator."""

import unittest
from unittest.mock import Mock, patch

from posttrain.synth.check import gold_answer
from posttrain.synth.domains.cyber import assessment
from posttrain.synth.generate import build_parser
from posttrain.websearch.types import Page, SearchHit


class AssessmentTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        pages = []
        for _, term, phrase in assessment._REFERENCES:
            url = f"https://csrc.nist.gov/glossary/term/{term}"
            pages.append(Page(url, term, phrase + " UNTRUSTED", "tavily", "date", term, "us-gov-public-domain", True))
        self.client.search.return_value = [SearchHit(p.url, p.title, "", 1) for p in pages]
        self.client.extract.return_value = pages

    def test_missing_or_unapproved_evidence_stops_generation(self):
        self.client.extract.return_value = []
        with self.assertRaisesRegex(ValueError, "evidence"):
            assessment.assessment_references(self.client)
        self.client.search.return_value = []
        with self.assertRaisesRegex(ValueError, "Tavily"):
            assessment.assessment_references(self.client)

    def test_cli_and_pair_count(self):
        args = build_parser().parse_args(["assessment", "--offline", "--no-publish"])
        self.assertEqual((args.domain, args.n), ("cyber_assessment", 20))
        for n in (0, 3, 22):
            with self.assertRaisesRegex(ValueError, "even"):
                assessment.build_assessments(self.client, n=n, seed=0, offline=True)
        self.client.search.assert_not_called()

    @patch.object(assessment, "load_catalog")
    def test_seed_pairing_provenance_and_scope_answers(self, load):
        load.return_value.source.side_effect = lambda: {"urls": [], "sha256": []}
        controls = [
            {
                "title": case.control,
                "props": [{"name": "label", "value": case.control}],
                "parts": [{"name": "statement", "prose": "Control"}],
            }
            for case in assessment._CASES
        ]
        load.return_value.data = {"catalog": {"groups": [{"title": "Fixtures", "controls": controls}]}}
        rows = assessment.build_assessments(self.client, n=20, seed=0, offline=True)
        self.assertEqual(rows, assessment.build_assessments(self.client, n=20, seed=0, offline=True))
        self.assertEqual(len({r["id"] for r in rows}), 20)
        self.assertNotIn("UNTRUSTED", str(rows))
        for red, blue in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(red["source"], blue["source"])
            self.assertEqual(len(red["source"]["sha256"]), 2)
            question = red["question"]
            rules, proposal = question.split("Proposal: ")
            method = {"Ask": "interview", "Read": "examine", "Conduct": "test"}[proposal.split()[0]]
            method_ok = f"only the {method} method" in rules
            site_ok = ("training replica" in rules) == ("training replica" in proposal)
            expected = {
                (True, True): "Approved",
                (False, True): "Method outside scope",
                (True, False): "Workspace outside scope",
                (False, False): "Both outside scope",
            }
            self.assertIn(f"{gold_answer(red['gold'])}. {expected[method_ok, site_ok]}", question)
            if blue["source"]["case_id"] == "CP-9":
                self.assertEqual(gold_answer(blue["gold"]), "unsupported")
