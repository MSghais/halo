"""Agentic AA eval drivers: harbor commands and scoring, AutomationBench export, Briefcase grading."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from posttrain.datasets.catalog_lib import load_benchmarks
from posttrain.hub.agentic import automationbench, briefcase, terminal_bench


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


class TerminalBenchTests(unittest.TestCase):
    def test_command_carries_aa_settings(self):
        argv = terminal_bench.build_harbor_argv(
            "terminal_bench_science", served_model="student", base_url="https://x/v1",
            config_file=Path("/c.yaml"), jobs_dir=Path("/jobs"), job_name="j", n_concurrent=8,
        )
        self.assertEqual(argv[argv.index("-d") + 1], "terminal-bench-science/terminal-bench-science@0.1.0")
        self.assertEqual(argv[argv.index("-k") + 1], "3")
        self.assertEqual(argv[argv.index("-m") + 1], "openai/student")
        self.assertIn("config_file=/c.yaml", argv)
        self.assertIn("--yes", argv)  # a container cannot answer harbor's host-env prompt
        self.assertEqual(argv[argv.index("-r") + 1], "2")
        self.assertNotIn("-l", argv)
        smoke = terminal_bench.build_harbor_argv(
            "terminal_bench", served_model="s", base_url="u", config_file=Path("c"),
            jobs_dir=Path("j"), job_name="j", n_concurrent=1, n_tasks=2,
        )
        self.assertEqual(smoke[smoke.index("-l") + 1], "2")

    def test_coworker_bench_points_at_mercor_registry(self):
        argv = terminal_bench.build_harbor_argv(
            "coworker_bench", served_model="student", base_url="https://x/v1",
            config_file=Path("/c.yaml"), jobs_dir=Path("/jobs"), job_name="cb", n_concurrent=4,
            n_tasks=1,
            coworker_env={"CB_MODEL_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "or-test"},
        )
        self.assertEqual(argv[argv.index("-d") + 1], "mercor/coworker-bench@1")
        self.assertEqual(argv[argv.index("-a") + 1], "mini-swe-agent")
        self.assertEqual(argv[argv.index("-l") + 1], "1")
        self.assertEqual(argv[argv.index("-k") + 1], "1")
        self.assertIn("config_file=/c.yaml", argv)
        self.assertIn("--ve", argv)
        self.assertIn("CB_MODEL_PROVIDER=openrouter", argv)
        self.assertIn("OPENROUTER_API_KEY=or-test", argv)

    def test_coworker_bench_defaults_to_openrouter_key(self):
        with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
            terminal_bench.require_coworker_provider_key(["coworker_bench"], openrouter_api_key="")
        self.assertEqual(
            terminal_bench.require_coworker_provider_key(
                ["coworker_bench"], openrouter_api_key="or-test",
            ),
            "openrouter",
        )
        env = terminal_bench.coworker_provider_env(openrouter_api_key="or-test")
        self.assertEqual(env["CB_MODEL_PROVIDER"], "openrouter")
        self.assertEqual(env["OPENROUTER_API_KEY"], "or-test")
        with self.assertRaisesRegex(ValueError, "FIREWORKS_API_KEY"):
            terminal_bench.require_coworker_provider_key(
                ["coworker_bench"], provider="fireworks", fireworks_api_key="",
            )
        self.assertEqual(
            terminal_bench.require_coworker_provider_key(
                ["coworker_bench"], provider="fireworks", fireworks_api_key="fw-test",
            ),
            "fireworks",
        )
        terminal_bench.require_coworker_provider_key(["terminal_bench"], openrouter_api_key="")

    def test_agent_config_sets_step_cap_and_command_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bench, steps, timeout in (
                ("terminal_bench", 500, 30),
                ("terminal_bench_science", 1000, 30),
                ("coworker_bench", 2000, 300),
            ):
                config = yaml.safe_load(terminal_bench.write_agent_config(bench, Path(tmp) / "c.yaml").read_text())
                self.assertEqual(config["agent"]["step_limit"], steps)
                self.assertEqual(config["environment"]["timeout"], timeout)
                self.assertEqual(config["model"]["model_kwargs"]["temperature"], 0.0)

    def test_pass_at_1_counts_errored_and_missing_trials_as_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            write_json(job / "result.json", {"n_total_trials": 4})
            write_json(job / "t1" / "result.json", {"verifier_result": {"rewards": {"reward": 1}}})
            write_json(job / "t2" / "result.json", {"verifier_result": {"rewards": {"reward": 0}}})
            write_json(job / "t3" / "result.json", {"verifier_result": None, "exception_info": {"type": "Timeout"}})
            # The fourth trial never wrote a result.
            got = terminal_bench.score_job(job)
        self.assertEqual(got["metrics"]["pass_at_1,harbor"], 0.25)
        self.assertEqual((got["n"], got["n_errored"]), (4, 2))

    def test_missing_reward_counts_as_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            write_json(job / "result.json", {"n_total_trials": 2})
            write_json(job / "t1" / "result.json", {"verifier_result": {"rewards": {"reward": 1}}})
            write_json(job / "t2" / "result.json", {"verifier_result": None})
            got = terminal_bench.score_job(job)
        self.assertEqual(got["metrics"]["pass_at_1,harbor"], 0.5)
        self.assertEqual(got["n"], 2)

    def test_all_errored_can_refuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            write_json(job / "result.json", {"n_total_trials": 2})
            write_json(job / "t1" / "result.json", {"exception_info": {"type": "RuntimeError"}})
            write_json(job / "t2" / "result.json", {"exception_info": {"type": "RuntimeError"}})
            with self.assertRaisesRegex(RuntimeError, "all 2 harbor trials errored"):
                terminal_bench.score_job(job, refuse_all_errored=True)

    def test_unexpected_reward_keys_fail_loud(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            write_json(job / "result.json", {"n_total_trials": 1})
            write_json(job / "t1" / "result.json", {"trial_name": "t1", "verifier_result": {"rewards": {"score": 1}}})
            with self.assertRaisesRegex(ValueError, "no `reward` key"):
                terminal_bench.score_job(job)


class AutomationBenchTests(unittest.TestCase):
    def test_reads_pass_rate_and_partial_credit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e.json"
            write_json(path, {"meta": {"total_tasks": 600},
                              "summary": {"pass_rate": 0.1, "avg_score": 0.4, "aborted_tasks": ["a", "b"]}})
            got = automationbench.score_export(path)
        self.assertEqual(got["metrics"], {"pass_rate,automationbench": 0.1, "avg_score,automationbench": 0.4})
        self.assertEqual((got["n"], got["n_errored"]), (600, 2))

    def test_partial_export_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e.json"
            write_json(path, {"meta": {"total_tasks": 3, "partial": True}, "summary": {"avg_score": 0.2}})
            with self.assertRaises(KeyError):
                automationbench.score_export(path)

    def test_command_uses_aa_step_cap(self):
        argv = automationbench.build_argv(served_model="s", base_url="u", export_json=Path("e"), max_concurrent=4)
        self.assertEqual(argv[argv.index("--max-steps") + 1], "50")
        self.assertEqual(argv[argv.index("--num-examples") + 1], "-1")


def briefcase_fixture(root: Path) -> None:
    (root / "prompts").mkdir(parents=True)
    (root / "tasks").mkdir()
    (root / "summary_docs").mkdir()
    (root / "prompts" / "eval_system.txt").write_text("turns {max_turns} finish {finish_tool_name} abandon {abandon_task_finish}")
    (root / "prompts" / "eval_submission.txt").write_text(
        "{scenario_overview}|{week_overview}|{task}|{expected_output_filenames}|{finish_tool_name}|{abandon_task_finish}"
    )
    (root / "prompts" / "judge_system.txt").write_text("judge system")
    (root / "prompts" / "judge_user.txt").write_text(
        "<t>{task_markdown}</t><d>{check_description}</d><p>{score_1_criteria}</p><f>{score_0_criteria}</f>"
        "<s><<<SUBMISSION CONTENT MESSAGES>>></s>"
    )
    (root / "tasks" / "t1.md").write_text("Build the {deck}")  # braces in data stay literal
    (root / "summary_docs" / "s.md").write_text("scenario")
    (root / "summary_docs" / "w.md").write_text("week")
    task = {"task_id": "t1", "task_md_path": "tasks/t1.md", "deliverable_filenames": ["a.pptx", "b.srt"],
            "scenario_overview_path": "summary_docs/s.md", "week_overview_path": "summary_docs/w.md"}
    (root / "tasks.jsonl").write_text(json.dumps(task) + "\n")
    checks = [
        {"check_id": "A1", "task_id": "t1", "scoring_type": "binary", "check_type": "A",
         "taskdoer_output_file": "a.pptx", "check_description": "d1", "score_1_criteria": "p1", "score_0_criteria": "f1"},
        {"check_id": "C1", "task_id": "t1", "scoring_type": "binary", "check_type": "C",
         "taskdoer_output_file": "b.srt, b.mp4", "check_description": "d2", "score_1_criteria": "p2", "score_0_criteria": "f2"},
        {"check_id": "A2", "task_id": "t1", "scoring_type": "binary", "check_type": "A",
         "taskdoer_output_file": "missing.xlsx", "check_description": "d3", "score_1_criteria": "p3", "score_0_criteria": "f3"},
        {"check_id": "P1", "task_id": "t1", "scoring_type": "pairwise", "check_type": "P",
         "taskdoer_output_file": "a.pptx", "check_description": "x", "score_1_criteria": "x", "score_0_criteria": "x"},
    ]
    (root / "checks.jsonl").write_text("\n".join(json.dumps(c) for c in checks) + "\n")


class BriefcaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        briefcase_fixture(self.root)
        self.task = briefcase.load_tasks(self.root)[0]

    def test_prompts_render_aa_tool_names_and_deliverables(self):
        self.assertEqual(briefcase.system_prompt(self.root), "turns 500 finish finish abandon abandon_task_finish")
        self.assertEqual(
            briefcase.task_prompt(self.root, self.task),
            "scenario|week|Build the {deck}|- a.pptx\n- b.srt|finish|abandon_task_finish",
        )

    def test_only_binary_checks_are_graded(self):
        self.assertEqual([c["check_id"] for c in briefcase.binary_checks(self.root)], ["A1", "C1", "A2"])
        self.assertEqual(briefcase.check_files({"taskdoer_output_file": "b.srt, b.mp4"}), ["b.srt", "b.mp4"])

    def test_submission_blocks_sit_at_the_marker(self):
        blocks = [{"type": "text", "text": "FILE"}]
        check = briefcase.binary_checks(self.root)[0]
        system, user = briefcase.judge_conversation(self.root, self.task, check, blocks)
        self.assertEqual(system, {"role": "system", "content": "judge system"})
        self.assertEqual(user["content"][0]["text"], "<t>Build the {deck}</t><d>d1</d><p>p1</p><f>f1</f><s>")
        self.assertEqual(user["content"][1:], [blocks[0], {"type": "text", "text": "</s>"}])

    def test_grade_judges_submitted_checks_and_fails_unsubmitted_ones(self):
        seen = []

        def fake_judge(conversations, response_format):
            seen.extend(conversations)
            self.assertEqual(response_format, briefcase.JUDGE_RESPONSE_FORMAT)
            return [json.dumps({"passed": True, "reasoning": "ok"}), json.dumps({"passed": False, "reasoning": "no"})]

        submissions = {"t1": {"a.pptx": [{"type": "text", "text": "deck"}], "b.mp4": [{"type": "text", "text": "video"}]}}
        with patch.object(briefcase, "_judge_messages", return_value=fake_judge):
            got = briefcase.grade(self.root, submissions, ["t1"])
        self.assertEqual(len(seen), 2)  # A2's file was never submitted: no judge call
        self.assertIn({"type": "text", "text": "video"}, seen[1][1]["content"])
        self.assertEqual(got["verdicts"]["A2"]["passed"], False)
        self.assertAlmostEqual(got["metrics"]["rubric_pass_rate,judge"], 1 / 3)
        self.assertEqual(got["metrics"]["accuracy_pass_rate,judge"], 0.5)
        self.assertEqual(got["metrics"]["critical_insight_pass_rate,judge"], 0.0)
        self.assertEqual(got["n"], 3)


    def test_checks_of_tasks_that_did_not_run_are_left_out(self):
        with patch.object(briefcase, "_judge_messages") as judge, \
                self.assertRaisesRegex(ValueError, "no binary rubric checks"):
            briefcase.grade(self.root, {}, ["other"])
        judge.assert_not_called()


class BenchmarkRowTests(unittest.TestCase):
    def test_harness_rows_name_a_driver_and_a_headline_metric(self):
        rows = {k: v for k, v in load_benchmarks().items() if v.get("harness")}
        self.assertEqual(
            {k: v["harness"] for k, v in rows.items()},
            {
                "terminal_bench": "harbor",
                "terminal_bench_science": "harbor",
                "coworker_bench": "harbor",
                "automationbench": "automationbench",
                "aa_briefcase_lite": "stirrup",
            },
        )
        for key, spec in rows.items():
            with self.subTest(key=key):
                self.assertIsNone(spec["task"])
                self.assertTrue(spec["metric"])
        self.assertEqual(set(terminal_bench.DATASETS), {k for k, v in rows.items() if v["harness"] == "harbor"})
        self.assertTrue(rows["coworker_bench"].get("judge"))


if __name__ == "__main__":
    unittest.main()
