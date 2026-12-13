"""Offline tests for strict scoring of synthetic answers."""

import json
import unittest
from unittest.mock import Mock

from posttrain.synth.config import load_config
from posttrain.synth.rubric import WEIGHTS, review_answer
from posttrain.synth.teachers import open_roles


class RubricTests(unittest.TestCase):
    def setUp(self):
        self.roles = open_roles(load_config(), factory=lambda spec, provider: Mock())
        self.client = self.roles.decision_clients["judge"]
        self.reply = {
            "verdict": "accept",
            "reason": "The calculation supports the answer.",
            "scores": dict.fromkeys(WEIGHTS, 5),
            "unsupported_claims": [],
            "contradictions": [],
            "missing_information": [],
        }

    def review(self, evidence="4"):
        self.client.complete.return_value = json.dumps(self.reply)
        return review_answer(self.roles, question="Double two?", assistant="2 + 2 = 4", evidence=evidence)

    def test_weighted_result_keeps_raw_review(self):
        self.reply["scores"]["clarity"] = 3
        review = self.review()
        self.assertTrue(review["ok"])
        self.assertEqual(review["weighted_score"], 4.8)
        self.assertEqual(json.loads(review["teacher"]["text"]), self.reply)
        self.assertTrue(self.client.complete.call_args.kwargs["response_format"]["json_schema"]["strict"])

    def test_major_fault_overrides_high_average(self):
        for key in ("correctness", "reasoning_validity", "grounding"):
            self.reply["scores"][key] = 4
            self.assertFalse(self.review()["ok"])
            self.reply["scores"][key] = 5
        self.reply["unsupported_claims"] = ["Invented citation"]
        self.assertFalse(self.review()["ok"])
        self.reply["unsupported_claims"] = []
        self.reply["verdict"] = "reject"
        self.assertFalse(self.review()["ok"])

    def test_refuses_missing_and_invalid_scores(self):
        for bad in (True, "5", 6, 0, None, 4.5):
            self.reply["scores"]["clarity"] = bad
            self.assertEqual(self.review()["detail"], "invalid_review")
        del self.reply["scores"]["clarity"]
        self.assertEqual(self.review()["detail"], "invalid_review")

    def test_missing_evidence_and_self_review_skip_api(self):
        self.assertFalse(self.review(" ")["ok"])
        self.roles.decision_specs = {"judge": self.roles.specs["reasoning"]}
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.review()
        self.client.complete.assert_not_called()
