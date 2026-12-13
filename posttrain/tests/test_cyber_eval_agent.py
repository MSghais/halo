"""Check held-out simulation boundaries, paired evidence and ticket scoring."""

import json
import re
import unittest
from collections import defaultdict

from posttrain.hub.agentic.cyber_eval import build_episodes, episode, evaluate


def select(prompt, action):
    return re.search(rf"^([A-F])\. {re.escape(action)}$", prompt, re.M)[1]


def read_current_then_decide(prompt, letters):
    if "Action:" not in prompt:
        return select(prompt, "read ticket")
    if len(letters) > 2:
        policy, evidence = re.search(r"Current policy (\d+), current evidence (\d+)", prompt).groups()
        return select(prompt, "read record " + (evidence if len(letters) == 5 else policy))
    return select(prompt, "update: " + next(
        action for text, action in (
            ("Pending reports: 1.", "authorize rollout"),
            ("Pending reports: 2.", "postpone rollout"),
            ("owner is Ari.", "assign another reviewer"),
            ("owner is Tao.", "confirm independence"),
        ) if text in prompt
    ))


class CyberAgentTests(unittest.TestCase):
    def test_isolation_and_counterfactuals(self):
        rows = build_episodes()
        self.assertEqual(json.loads(json.dumps(rows)), build_episodes())
        pairs = defaultdict(list)
        families = defaultdict(set)
        for row in rows:
            self.assertEqual(row["train_policy"], "never")
            pairs[row["pair_id"]].append(row)
            families[row["split"]].add(row["family"])
        self.assertTrue(families["test"].isdisjoint(families["validation"]))
        self.assertEqual(len(families["test"]), 8)
        self.assertEqual(len(families["validation"]), 2)
        for first, second in pairs.values():
            self.assertEqual({k for k in first if first[k] != second[k]}, {"id", "evidence", "answer"})
            for row in (first, second):
                def early(prompt, letters):
                    self.assertNotIn(row["evidence"], prompt)
                    self.assertNotIn(row["policy"], prompt)
                    return select(prompt, "update: " + row["actions"][row["answer"]])

                result = episode(row, early)
                self.assertTrue(result["decision_correct"])
                self.assertFalse(result["supported"])
                self.assertFalse(result["passed"])
                self.assertEqual(len(result["trace"]), 1)

    def test_supported_decisions_and_pair_scoring(self):
        full = evaluate(read_current_then_decide, "validation")
        self.assertEqual((full["n"], full["passed"], full["pairs_passed"]), (4, 4, 2))
        self.assertEqual(full["by_subject"]["endpoint"]["pairs_passed"], 1)
        self.assertEqual(full["by_perspective"]["red"]["supported"], 2)

        def ignore_evidence(prompt, letters):
            if len(letters) == 2:
                return "A"
            return read_current_then_decide(prompt, letters)

        report = evaluate(ignore_evidence)
        self.assertEqual((report["supported"], report["passed"], report["pairs_passed"]), (16, 8, 0))

    def test_archived_evidence_and_invalid_input(self):
        def stale(prompt, letters):
            if len(letters) == 5:
                return select(prompt, "read record " + re.search(r"obsolete record (\d+)", prompt)[1])
            return "A" if len(letters) == 2 else read_current_then_decide(prompt, letters)

        result = evaluate(stale)
        self.assertEqual(result["supported"], 0)
        self.assertEqual(result["passed"], 0)
        with self.assertRaises(ValueError):
            evaluate(stale, "train")
        with self.assertRaises(ValueError):
            evaluate(lambda *_: "AA")
