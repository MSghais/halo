"""Question generation gates with offline teacher replies."""

import json
import unittest
from unittest.mock import Mock

from posttrain.synth.config import apply_cli_overrides, load_config
from posttrain.synth.questions import generate_question
from posttrain.synth.teachers import open_roles

ORIGINAL = "Pick the greater value.\nA. 2\nB. 3\nEnd with exactly one line: Final: <letter>"
REWRITE = ORIGINAL.replace("Pick the greater value.", "Which option has the greater numerical value?")
REVIEW = {
    "verdict": "accept",
    "reason": "The options and comparison are identical.",
    "task_type": "comparison",
    "reasoning_skill": "numerical",
    "difficulty": "easy",
}


class QuestionTests(unittest.TestCase):
    def setUp(self):
        self.roles = open_roles(load_config(), factory=lambda spec, provider: Mock())
        self.writer = self.roles.clients["question"].complete
        self.writer.return_value = REWRITE
        self.judge = self.roles.decision_clients["judge"].complete
        self.judge.return_value = json.dumps(REVIEW)

    def test_blind_rewrite_keeps_metadata_and_both_teacher_responses(self):
        result = generate_question(self.roles, question=ORIGINAL, domain="math")
        self.assertTrue(result["ok"])
        self.assertEqual(result["question"], REWRITE)
        self.assertEqual(result["reasoning_skill"], "numerical")
        self.assertEqual(result["teacher"]["text"], REWRITE)
        self.assertEqual(result["judge"]["text"], self.judge.return_value)
        self.assertEqual(json.loads(self.writer.call_args.args[0][-1]["content"]), {"original": ORIGINAL, "domain": "math"})
        self.roles.clients["reasoning"].complete.assert_not_called()

    def test_structural_errors_do_not_spend_judge_calls(self):
        for value in ("", ORIGINAL.lower(), REWRITE.replace("A.", "B."), REWRITE + "\nFinal: B", REWRITE + " 42"):
            with self.subTest(value=value):
                self.writer.return_value = value
                self.assertFalse(generate_question(self.roles, question=ORIGINAL, domain="math")["ok"])
        self.judge.assert_not_called()

    def test_rejects_semantic_drift_or_malformed_review(self):
        for verdict in ({**REVIEW, "verdict": "reject"}, {**REVIEW, "difficulty": "expert"}, {}, None):
            with self.subTest(verdict=verdict):
                self.judge.return_value = json.dumps(verdict)
                result = generate_question(self.roles, question=ORIGINAL, domain="math")
                self.assertFalse(result["ok"])
                self.assertIn("judge", result)

    def test_no_self_review(self):
        cfg = apply_cli_overrides(load_config(), question_model="gemini-3.8-flash")
        roles = open_roles(cfg, factory=lambda spec, provider: Mock())
        with self.assertRaisesRegex(ValueError, "distinct"):
            generate_question(roles, question=ORIGINAL, domain="math")
        roles.clients["question"].complete.assert_not_called()
