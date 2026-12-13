"""Code mode: puzzle parsing, sandboxed gold, exact output check, row writing and exports."""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrain.synth.code import (
    build_solver_question,
    check_predicted_output,
    execute_gold,
    generate_code,
    parse_puzzle,
    validate_code_release,
)
from posttrain.synth.config import SandboxSettings, apply_cli_overrides, load_config, resolve_roles
from posttrain.synth.export import build_dpo_rows, build_grpo_offline_rows, build_prompts_rows
from posttrain.synth.sandbox import SandboxResult, run_python
from posttrain.synth.teachers import RoleClients
from posttrain.synth.writer import RunWriter
from posttrain.tests.test_synth import FakeCompleter

PUZZLE = "```python\ndef f(xs):\n    return [x * 2 for x in xs if x % 2]\n```\nCall: f([1, 2, 3])"
SETTINGS = SandboxSettings()


def _local_runner(script: str, *, settings: SandboxSettings, env=None) -> SandboxResult:
    """Runs trusted test snippets in-process; the real sandbox is covered by DockerSandboxTests."""
    namespace: dict = {}
    out: list[str] = []
    namespace["sys"] = type("S", (), {"stdout": type("O", (), {"write": staticmethod(out.append)})})
    try:
        exec(script.replace("import sys\n", ""), namespace)  # noqa: S102 — fixed test strings only
    except Exception as exc:  # noqa: BLE001 — mirrors a non-zero exit
        return SandboxResult("error", "", repr(exc))
    return SandboxResult("ok", "".join(out), "")


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(["docker", "image", "inspect", SETTINGS.image], capture_output=True, check=False)
    return probe.returncode == 0


class PuzzleTests(unittest.TestCase):
    def test_parse_accepts_a_function_and_literal_call(self):
        self.assertEqual(parse_puzzle(PUZZLE), ("def f(xs):\n    return [x * 2 for x in xs if x % 2]", "f([1, 2, 3])"))

    def test_parse_rejects_unsafe_or_malformed_puzzles(self):
        cases = {
            "```python\nimport os\ndef f():\n    return 1\n```\nCall: f()": "puzzle_forbidden",
            "```python\ndef f():\n    return open('x').read()\n```\nCall: f()": "puzzle_forbidden",
            "```python\ndef f(x):\n    return x.__class__\n```\nCall: f(1)": "puzzle_forbidden",
            "```python\nX = 3\ndef f():\n    return X\n```\nCall: f()": "puzzle_top_level_code",
            "```python\ndef g():\n    return 1\n```\nCall: f()": "puzzle_no_f",
            "```python\ndef f(x):\n    return x\n```\nCall: f(len('a'))": "puzzle_bad_call",
            "def f(): return 1\nCall: f()": "puzzle_format",
        }
        for reply, reason in cases.items():
            self.assertEqual(parse_puzzle(reply), reason, reply)

    def test_gold_comes_from_execution_and_must_be_deterministic(self):
        code, call = parse_puzzle(PUZZLE)
        self.assertEqual(execute_gold(code, call, settings=SETTINGS, runner=_local_runner), ([2, 6], "[2, 6]"))
        flaky_outputs = iter(["['a', 'b']", "['b', 'a']"])

        def flaky(script, *, settings, env=None):
            return SandboxResult("ok", next(flaky_outputs), "")

        self.assertEqual(execute_gold(code, call, settings=SETTINGS, runner=flaky), "exec_nondeterministic")
        self.assertEqual(
            execute_gold("def f():\n    return 1 / 0", "f()", settings=SETTINGS, runner=_local_runner),
            "exec_error",
        )
        self.assertEqual(
            execute_gold("def f():\n    return range(3)", "f()", settings=SETTINGS, runner=_local_runner),
            "gold_not_literal",
        )

    def test_output_check_is_exact_including_type(self):
        self.assertTrue(check_predicted_output("trace\nFinal: [2, 6]", "[2, 6]")["ok"])
        self.assertTrue(check_predicted_output("Final: ['a','b']", "['a', 'b']")["ok"])
        for wrong in ("Final: (2, 6)", "Final: [2, 6.0]", "Final: [6, 2]", "Final: two and six", "no final"):
            verdict = check_predicted_output(wrong, "[2, 6]")
            self.assertEqual((verdict["ok"], verdict["verdict"]), (False, "mismatch"), wrong)
        self.assertFalse(check_predicted_output("Final: True", "1")["ok"])


class CodeReleaseTests(unittest.TestCase):
    def _rows(self, assistant, gold="[2, 6]"):
        question = "What does f return?"
        train = {"id": "code-1", "messages": [{"role": "user", "content": question},
                                              {"role": "assistant", "content": assistant}]}
        side = {"id": "code-1", "kept": True, "question": question, "assistant": assistant, "gold": gold}
        return train, side

    def test_traced_correct_row_publishes(self):
        validate_code_release(*([row] for row in self._rows("Doubles 1 and 3.\nFinal: [2, 6]")))

    def test_bare_wrong_or_unmatched_rows_are_refused(self):
        for assistant, gold, message in [("Final: [2, 6]", "[2, 6]", "without a trace"),
                                         ("Doubles them.\nFinal: [2, 7]", "[2, 6]", "executed value")]:
            train, side = self._rows(assistant, gold)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                validate_code_release([train], [side])
        train, side = self._rows("Doubles 1 and 3.\nFinal: [2, 6]")
        side["kept"] = False
        with self.assertRaisesRegex(ValueError, "no matching kept"):
            validate_code_release([train], [side])


class GenerateCodeTests(unittest.TestCase):
    def _run(self, generator_replies, solver_replies, **overrides):
        cfg = apply_cli_overrides(load_config(), no_publish=True, **overrides)
        generator, solver = FakeCompleter(generator_replies, "gen"), FakeCompleter(solver_replies, "solver")
        roles = RoleClients(
            specs=resolve_roles(cfg),
            clients={"question": generator, "reasoning": solver, "answer": solver},
            temperature=0.4,
            max_tokens=256,
        )
        with tempfile.TemporaryDirectory() as tmp:
            writer = RunWriter.open("code", root=Path(tmp))
            with writer:
                summary = generate_code(domain="code", cfg=cfg, roles=roles, writer=writer, runner=_local_runner)
            train = [json.loads(line) for line in writer.train_path.read_text().splitlines() if line]
            side = [json.loads(line) for line in writer.sidecar_path.read_text().splitlines() if line]
        return summary, train, side, solver

    @patch("posttrain.synth.code.judge_reasoning_supports_final")
    def test_correct_value_needs_a_supported_trace(self, judge):
        judge.return_value = {"ok": False, "teacher": {"name": "grader"}}
        summary, train, side, _ = self._run(
            [PUZZLE], ["Final: [2, 6]", "Double the even values.\nFinal: [2, 6]"], n=1, samples=2
        )
        self.assertEqual(train, [])
        self.assertEqual(summary["reject_reasons"], {"missing_trace": 1, "unsupported_trace": 1})
        self.assertFalse(side[1]["check"]["judge"]["ok"])
        judge.assert_called_once()

    @patch("posttrain.synth.code.judge_reasoning_supports_final")
    def test_solver_never_sees_gold_and_wrong_then_right_is_kept(self, judge):
        judge.return_value = {"ok": True, "teacher": {"name": "grader"}}
        summary, train, side, solver = self._run(
            [PUZZLE], ["guess\nFinal: [2, 4, 6]", "trace\nFinal: [2, 6]"], n=1, samples=2
        )
        self.assertEqual(summary["kept"], 1)
        self.assertNotIn("[2, 6]", solver.calls[0][-1]["content"])
        self.assertEqual(train[0]["messages"][0]["content"], build_solver_question(*parse_puzzle(PUZZLE)))
        self.assertEqual([s["kept"] for s in side], [False, True])
        self.assertEqual(side[1]["gold"], "[2, 6]")
        self.assertEqual(side[1]["task_type"], "output_prediction")
        # Execution decided both verdicts for offline GRPO; DPO needs student rollouts.
        self.assertEqual(build_grpo_offline_rows(side)[0]["rewards"], [0.0, 1.0])
        self.assertEqual(build_dpo_rows(side), [])
        side_with_student = [dict(side[0]), dict(side[1])]
        side_with_student[0]["check"] = {
            **side[0]["check"],
            "student": {
                "method": "student_pass_at_k",
                "ok": True,
                "pass_rate": 0.5,
                "rollouts": [
                    {
                        "text": "guess\nFinal: [2, 4, 6]",
                        "verdict": "mismatch",
                        "length": len("guess\nFinal: [2, 4, 6]"),
                    },
                    {
                        "text": "trace\nFinal: [2, 6]",
                        "verdict": "match",
                        "length": len("trace\nFinal: [2, 6]"),
                    },
                ],
            },
        }
        self.assertEqual(
            build_dpo_rows(side_with_student)[0]["rejected"][0]["content"],
            "guess\nFinal: [2, 4, 6]",
        )
        self.assertEqual(build_prompts_rows(side)[0]["answer"], "[2, 6]")
        self.assertNotIn("license", side[0]["source"])  # generated rows carry no source licence

    def test_known_questions_from_an_earlier_run_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            earlier = Path(tmp) / "earlier_sidecar.jsonl"
            earlier.write_text(json.dumps({"question": build_solver_question(*parse_puzzle(PUZZLE))}) + "\n")
            cfg = apply_cli_overrides(load_config(), no_publish=True, n=1, samples=1)
            solver = FakeCompleter([], "solver")
            roles = RoleClients(
                specs=resolve_roles(cfg),
                clients={"question": FakeCompleter([PUZZLE] * 3, "gen"), "reasoning": solver, "answer": solver},
                temperature=0.4,
                max_tokens=256,
            )
            writer = RunWriter.open("code", root=Path(tmp))
            with writer:
                summary = generate_code(domain="code", cfg=cfg, roles=roles, writer=writer,
                                        known_paths=[earlier], runner=_local_runner)
        self.assertEqual((summary["kept"], summary["reject_reasons"]), (0, {"duplicate": 3}))
        self.assertEqual(solver.calls, [])

    def test_broken_puzzles_are_retried_without_calling_the_solver(self):
        summary, train, side, solver = self._run(
            ["no code here", "```python\ndef f():\n    return 1/0\n```\nCall: f()", PUZZLE],
            ["Double 1 and 3.\nFinal: [2, 6]"],
            n=1, samples=1, no_judge=True,
        )
        self.assertEqual(summary["kept"], 1)
        self.assertEqual(len(solver.calls), 1)
        self.assertEqual(summary["reject_reasons"], {"puzzle_format": 1, "exec_error": 1})


@unittest.skipUnless(_docker_ready(), "Docker or the sandbox image is not available")
class DockerSandboxTests(unittest.TestCase):
    def test_sandbox_isolates_and_limits(self):
        quick = dataclasses.replace(SETTINGS, timeout_s=3)
        self.assertEqual(run_python("print(6 * 7)", settings=quick).stdout.strip(), "42")
        net = "import urllib.request\nurllib.request.urlopen('http://example.com', timeout=2)"
        self.assertEqual(run_python(net, settings=quick).status, "error")
        self.assertEqual(run_python("open('/etc/x', 'w')", settings=quick).status, "error")
        self.assertEqual(run_python("while True:\n    pass", settings=quick).status, "timeout")
        code, call = parse_puzzle(PUZZLE)
        self.assertEqual(execute_gold(code, call, settings=quick), ([2, 6], "[2, 6]"))


if __name__ == "__main__":
    unittest.main()
