"""Regression cases for incomplete and unverified WebInstruct math examples."""

import json
import tempfile
import unittest
from pathlib import Path

from posttrain.synth.config import apply_cli_overrides, load_config
from posttrain.synth.controller import gate_template_row
from posttrain.synth.domains.math.verification import check_math_answer, incomplete_question
from posttrain.synth.template import generate_template
from posttrain.synth.writer import RunWriter
from posttrain.tests.test_synth_controller import ScriptedCompleter, build_roles


class MathVerificationTests(unittest.TestCase):
    def test_incomplete_seed_skips_teacher_and_records_rejection(self):
        question = "What proportion of the minimum-variance portfolio would be invested in stock B?"
        cfg = apply_cli_overrides(load_config(), n=1, no_publish=True)
        roles = build_roles(cfg, ScriptedCompleter([]))
        with tempfile.TemporaryDirectory() as tmp:
            with RunWriter.open("math", root=Path(tmp)) as writer:
                generate_template(
                    domain="math", cfg=cfg, roles=roles, writer=writer,
                    seeds=[{"question": question, "gold": "85.39%"}],
                )
            self.assertEqual(writer.train_path.read_text(), "")
            self.assertTrue(json.loads(writer.sidecar_path.read_text())["id"].startswith("math-"))
            self.assertEqual(json.loads(writer.sidecar_path.read_text())["check"]["detail"], "incomplete_question")
        self.assertTrue(incomplete_question("Find the slope from the graph below."))
        self.assertFalse(incomplete_question("Calculate the slope through (1, 2) and (3, 5)."))

    def test_contradictory_percentage_cannot_be_rescued_by_judge(self):
        cfg = apply_cli_overrides(load_config(), no_teacher_fallback=True)
        for final in ["0.2642 (26.42%)", "0.8539 (26.42%)", "0.8539 or 0.2642", "85%"]:
            with self.subTest(final=final):
                roles = build_roles(cfg, ScriptedCompleter([f"Calculation.\nFinal: {final}"]), ScriptedCompleter([]))
                _, _, _, check, _, _ = gate_template_row(
                    roles, cfg=cfg, domain="math", question="Write 8539/10000 as a percentage.", gold="85.39%"
                )
                self.assertEqual(check["verdict"], "mismatch")
                self.assertFalse(check["ok"])

    def test_rational_answers(self):
        for final in ["0.8539 (85.39%)", "85.39%", "8539/10000", r"\frac{8539}{10000}"]:
            check = check_math_answer(f"Final: {final}", "85.39%", question="Convert 8539/10000.")
            self.assertEqual(check["verdict"], "match")
            self.assertEqual(check["compare"], "rational")

    def test_exact_matrix_entries_and_shape(self):
        gold = r"\frac{1}{5}\left(\begin{array}{cc}1 & -2 \\ 3 & 4 \\\end{array}\right)"
        for answer, ok in [
            ("[[1/5,-2/5],[3/5,4/5]]", True),
            ("(1/5)[[1,-2],[3,4]]", True),
            ("(1/5)[[1,-2],[3,5]]", False),
            ("[[1/5,-2/5,3/5,4/5]]", False),
        ]:
            check = check_math_answer("Final: " + answer, gold, question="Find the matrix.")
            self.assertEqual(check["compare"], "rational_matrix")
            self.assertEqual(check["ok"], ok)
