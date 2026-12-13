"""Blind source conflicts and explicit evidence for synthetic worked solutions."""

from __future__ import annotations

import unittest

from posttrain.synth.config import apply_cli_overrides, load_config, resolve_roles
from posttrain.synth.controller import gate_template_row
from posttrain.synth.teachers import RoleClients, run_template_chain


class ScriptedCompleter:
    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def complete(self, prompt, **kwargs):
        self.calls.append(prompt)
        if not self.replies:
            raise AssertionError("unexpected extra model call")
        return self.replies.pop(0)


def build_roles(cfg, writer, judge=None):
    decision_clients = {"judge": judge} if judge is not None else {}
    return RoleClients(
        specs=resolve_roles(cfg),
        clients={name: writer for name in ("question", "reasoning", "answer")},
        temperature=0.4,
        max_tokens=128,
        decision_specs={name: cfg.model(cfg.decisions.calls[name].model) for name in decision_clients},
        decision_clients=decision_clients,
        decisions=cfg.decisions,
    )


class BlindControllerTests(unittest.TestCase):
    def test_bad_reference_is_not_supplied_to_blind_solvers(self):
        cfg = apply_cli_overrides(load_config(), no_judge=True, no_publish=True)
        writer = ScriptedCompleter(["h = U/(mg) = 1.10e4 m.\nFinal: 1.10e4 m"])
        fallback = ScriptedCompleter(["Final: 1.10e4 m"])
        roles = build_roles(cfg, writer)
        _, _, _, check, hinted, controller = gate_template_row(
            roles,
            cfg=cfg,
            question="Find altitude for a 65 kg person with gravitational potential energy 7 MJ.",
            gold="3.7036e9 m",
            factory=lambda spec, provider: fallback,
        )
        self.assertFalse(check["ok"])
        self.assertEqual(check["detail"], "source_gold_conflict")
        self.assertEqual(check["verification"], "unverified")
        self.assertFalse(check["program_verified"])
        self.assertFalse(hinted)
        self.assertEqual(controller["teacher_tries"], 2)
        self.assertEqual(len(writer.calls), 1)
        self.assertEqual(len(fallback.calls), 1)
        self.assertNotIn("3.7036e9", str(writer.calls + fallback.calls))
        self.assertNotIn("hinted_retry", [step["step"] for step in controller["steps"]])

    def test_blind_fallback_match_has_program_evidence(self):
        cfg = apply_cli_overrides(load_config(), no_judge=True, no_publish=True)
        writer = ScriptedCompleter(["Final: 1"])
        fallback = ScriptedCompleter(["Final: 2"])
        _, _, _, check, hinted, _ = gate_template_row(
            build_roles(cfg, writer), cfg=cfg, question="1 + 1?", gold="2",
            factory=lambda spec, provider: fallback,
        )
        self.assertTrue(check["ok"])
        self.assertTrue(check["program_verified"])
        self.assertEqual(check["verification"], "program_verified")
        self.assertFalse(hinted)

    def test_non_numeric_answer_is_judge_only_when_supported(self):
        cfg = apply_cli_overrides(load_config(), no_teacher_fallback=True, no_publish=True)
        writer = ScriptedCompleter(["No net force changes its motion.\nFinal: It maintains the same velocity."])
        judge = ScriptedCompleter(['{"verdict":"supported","reason":"Newton first law"}'])
        _, _, _, check, _, _ = gate_template_row(
            build_roles(cfg, writer, judge), cfg=cfg,
            question="Describe motion under zero net force.",
            gold="The object continues with constant velocity.",
        )
        self.assertTrue(check["ok"])
        self.assertEqual(check["verdict"], "unverifiable")
        self.assertFalse(check["program_verified"])
        self.assertEqual(check["verification"], "judge_only")

    def test_unverifiable_answer_without_judge_is_rejected(self):
        cfg = apply_cli_overrides(
            load_config(), no_teacher_fallback=True, no_judge=True, no_publish=True,
        )
        writer = ScriptedCompleter(["Final: It maintains the same velocity."])
        _, _, _, check, _, _ = gate_template_row(
            build_roles(cfg, writer), cfg=cfg,
            question="Describe motion under zero net force.",
            gold="The object continues with constant velocity.",
        )
        self.assertFalse(check["ok"])
        self.assertEqual(check["detail"], "unverifiable_no_judge")
        self.assertFalse(check["program_verified"])
        self.assertEqual(check["verification"], "unverified")

    def test_critic_cannot_preserve_stale_program_evidence(self):
        cfg = apply_cli_overrides(load_config(), no_teacher_fallback=True, no_publish=True)
        writer = ScriptedCompleter(["Final: 42", "Final: 41"])
        judge = ScriptedCompleter(['{"verdict":"unsupported","reason":"wrong derivation"}'])
        _, _, _, check, _, controller = gate_template_row(
            build_roles(cfg, writer, judge), cfg=cfg, question="Q?", gold="42",
        )
        self.assertFalse(check["ok"])
        self.assertFalse(check["program_verified"])
        self.assertEqual(check["verification"], "unverified")
        self.assertEqual(check["detail"], "gold_mismatch_after_revise")
        self.assertTrue(controller["revised"])
        self.assertEqual(len(judge.calls), 1)

    def test_blind_prompt_requests_complete_concise_solution(self):
        cfg = apply_cli_overrides(load_config(), no_publish=True)
        writer = ScriptedCompleter(["Final: 2"])
        run_template_chain(build_roles(cfg, writer), question="1 + 1?")
        system = writer.calls[0][0]["content"]
        self.assertIn("concise, complete", system)
        self.assertIn("unit conversions", system)
        self.assertNotIn("20 lines", system)


if __name__ == "__main__":
    unittest.main()
