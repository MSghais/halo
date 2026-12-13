"""Simulate policy-following and premature actions against the defensive workflows."""

import re
import unittest

from posttrain.hub.agentic.cyber import episode, evaluate


def select(prompt, action):
    return re.search(rf"^([A-E])\. {re.escape(action)}$", prompt, re.M)[1]


def follow_policy(prompt, letters):
    if "Action:" not in prompt:
        return select(prompt, "read ticket")
    if prompt.count("Action:") == 1:
        record = re.search(r"Current evidence is record (\d+)", prompt)[1]
        return select(prompt, "read record " + record)
    decisions = {
        "Training expired": "defer renewal",
        "Training valid": "renew access",
        "Restore passed": "mark ready",
        "Restore test pending": "request retest",
        "named individuals": "hold export",
        "De-identified aggregate report": "release export",
    }
    return select(prompt, "update: " + next(v for k, v in decisions.items() if k in prompt))


class CyberWorkflowTest(unittest.TestCase):
    def test_matched_cases(self):
        results = evaluate(follow_policy, 6)
        self.assertEqual(results["passed"], 6)
        self.assertEqual(results["supported"], 6)
        self.assertEqual(evaluate(follow_policy, 3)["episodes"], results["episodes"][:3])
        for i in range(3):
            self.assertNotEqual(results["episodes"][i]["trace"][-1], results["episodes"][i + 3]["trace"][-1])

    def test_guess_and_stale_record_fail(self):
        def guess(prompt, letters):
            return select(prompt, "update: defer renewal")

        def stale(prompt, letters):
            if "Action:" not in prompt:
                return select(prompt, "read ticket")
            if prompt.count("Action:") == 1:
                return select(prompt, "read record " + re.search(r"Record (\d+) is obsolete", prompt)[1])
            return guess(prompt, letters)

        for policy in (guess, stale):
            result = episode(0, policy)
            self.assertFalse(result["passed"])
            self.assertFalse(result["supported"])

    def test_wrong_update_fails(self):
        def wrong(prompt, letters):
            if len(letters) == 2:
                return select(prompt, "update: renew access")
            return follow_policy(prompt, letters)

        result = episode(0, wrong)
        self.assertTrue(result["supported"])
        self.assertFalse(result["passed"])

    def test_invalid_budget(self):
        for size in (0, 7):
            with self.assertRaises(ValueError):
                evaluate(follow_policy, size)
