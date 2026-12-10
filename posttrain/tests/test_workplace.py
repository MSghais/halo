"""Workplace tool-trace synth: program checks, holdouts, and offline GRPO export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from posttrain.synth.export import build_grpo_offline_rows, write_exports
from posttrain.synth.workplace import (
    HELD_OUT_TASK_MARKERS,
    check_workplace_trace,
    generate_workplace,
    iter_scenarios,
    reject_held_out_prompt,
    render_tool_call,
)
from posttrain.synth.writer import RunWriter


class WorkplaceCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scenarios = {s.id: s for s in iter_scenarios()}

    def test_bank_avoids_coworker_bench_markers(self) -> None:
        for scenario in self.scenarios.values():
            self.assertIsNone(reject_held_out_prompt(scenario.question))
            self.assertIsNone(reject_held_out_prompt(scenario.id))
        self.assertIn("office-manager-visitor-directions", HELD_OUT_TASK_MARKERS)

    def test_good_completions_pass(self) -> None:
        for scenario in self.scenarios.values():
            got = check_workplace_trace(scenario.good, scenario)
            self.assertTrue(got["ok"], msg=(scenario.id, got))
            self.assertEqual(got["method"], "workplace_trace")
            self.assertEqual(got["verdict"], "match")

    def test_bad_completions_fail(self) -> None:
        for scenario in self.scenarios.values():
            self.assertTrue(scenario.bad, msg=scenario.id)
            for assistant in scenario.bad:
                got = check_workplace_trace(assistant, scenario)
                self.assertFalse(got["ok"], msg=(scenario.id, got))

    def test_missing_wait_fails(self) -> None:
        scenario = self.scenarios["gw-finance-hold-invoice"]
        no_wait = render_tool_call(
            "mail.send",
            to="ap@bluepine.example",
            subject="x",
            body="pending internal checks",
        )
        got = check_workplace_trace(no_wait, scenario)
        self.assertFalse(got["ok"])
        self.assertIn("missing_wait", got["detail"])


class WorkplaceGenerateTests(unittest.TestCase):
    def test_generate_writes_train_and_grpo_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with RunWriter.open("general_worker", root=root) as writer:
                summary = generate_workplace(
                    domain="general_worker", writer=writer, n=3, samples=2
                )
            self.assertEqual(summary["n_scenarios"], 3)
            self.assertEqual(summary["kept"], 3)
            train = (root / "general_worker" / "train.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(train), 3)
            sidecar = [
                json.loads(line)
                for line in (root / "general_worker" / "sidecar.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(sidecar), 6)  # 3 scenarios × 2 samples
            exports = write_exports(root / "general_worker")
            self.assertGreaterEqual(exports["exports"]["grpo_offline"]["rows"], 1)
            grpo = [
                json.loads(line)
                for line in (root / "general_worker" / "grpo_offline.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(grpo), 3)
            for row in grpo:
                self.assertGreaterEqual(len(row["completions"]), 2)
                self.assertEqual(len(row["completions"]), len(row["rewards"]))
                self.assertIn(1.0, row["rewards"])
                self.assertIn(0.0, row["rewards"])

    def test_build_grpo_uses_program_ok(self) -> None:
        side = [
            {
                "id": "a",
                "mode": "tool_trace",
                "domain": "general_worker",
                "sample": 0,
                "kept": True,
                "question": "q",
                "assistant": "good",
                "check": {"method": "workplace_trace", "ok": True, "verdict": "match"},
            },
            {
                "id": "a",
                "mode": "tool_trace",
                "domain": "general_worker",
                "sample": 1,
                "kept": False,
                "question": "q",
                "assistant": "bad",
                "check": {"method": "workplace_trace", "ok": False, "verdict": "mismatch"},
            },
        ]
        rows = build_grpo_offline_rows(side)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rewards"], [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
