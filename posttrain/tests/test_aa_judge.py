"""AA Intelligence Index judge grading and the stretch/judge routing of catalog evals."""

import importlib.util
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from posttrain.datasets.catalog_lib import judge_model_name, judged_tasks, lm_eval_tasks

_UTILS = Path(__file__).resolve().parent.parent / "hub" / "tasks" / "aa_intelligence" / "utils.py"
_spec = importlib.util.spec_from_file_location("aa_judge_utils", _UTILS)
judge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(judge)


class FakeJudge:
    """An OpenAI-compatible chat endpoint returning scripted contents, failing first if asked."""

    def __init__(self, contents, fail_first=0):
        self.contents, self.fail_first, self.requests = list(contents), fail_first, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                if outer.fail_first:
                    outer.fail_first -= 1
                    self.send_response(503)
                    self.end_headers()
                    return
                body = json.dumps({
                    "choices": [{"message": {"content": outer.contents.pop(0)}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 7},
                }).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.env = {
            "JUDGE_API_KEY": "k", "JUDGE_MODEL": "judge-m", "JUDGE_MAX_CONCURRENCY": "1",
            "JUDGE_BASE_URL": f"http://127.0.0.1:{self.server.server_port}/v1",
        }

    def close(self):
        self.server.shutdown()


OMNI_DOC = {"domain": "Finance", "subtopic": "Accounting", "question_id": "7", "question": "Q?", "answer": "A"}
HLE_DOC = {"question": "Q?", "answer": "42", "answer_type": "exactMatch", "image": ""}


class OmniscienceScoringTests(unittest.TestCase):
    def test_index_and_hallucination_rate_follow_aa_formulas(self):
        grades = ["CORRECT"] * 3 + ["INCORRECT"] * 2 + ["PARTIAL_ANSWER", "NOT_ATTEMPTED", "NOT_ATTEMPTED"]
        rows = [judge.omniscience_results(OMNI_DOC, [g]) for g in grades]
        self.assertEqual(sum(r["accuracy"] for r in rows) / len(rows), 3 / 8)
        # 100 * (correct - incorrect) / total
        self.assertEqual(sum(r["omniscience_index"] for r in rows) / len(rows), 100 * (3 - 2) / 8)
        # incorrect / (partial + incorrect + not attempted)
        self.assertEqual(judge.hallucination_rate([r["hallucination_rate"] for r in rows]), 2 / 5)

    def test_all_correct_has_no_hallucination(self):
        self.assertEqual(judge.hallucination_rate(["CORRECT", "CORRECT"]), 0.0)


class CalibrationTests(unittest.TestCase):
    def test_matches_upstream_and_skips_the_last_bin(self):
        # 300 items -> bins [0,100), [100,200), [200,300); upstream scores only the first two.
        items = [(0.9, 0)] * 100 + [(0.5, 1)] * 100 + [(1.0, 0)] * 100
        # sorted by confidence: 0.5 (all right) then 0.9 (all wrong): errors 0.5 and 0.9.
        expected = 100 * round(((100 / 300) * 0.5**2 + (100 / 300) * 0.9**2) ** 0.5, 2)
        self.assertAlmostEqual(judge.calibration_error(items), expected)

    def test_too_few_items_is_not_a_number(self):
        self.assertNotEqual(judge.calibration_error([(0.5, 1)] * 150), judge.calibration_error([(0.5, 1)] * 150))


class JudgeClientTests(unittest.TestCase):
    def test_grades_in_document_order_and_retries_server_errors(self):
        fake = FakeJudge(["B", "a"], fail_first=1)
        self.addCleanup(fake.close)
        with patch.dict(os.environ, fake.env), patch.object(judge.time, "sleep"):
            out = judge.judge_omniscience([["wrong"], ["right"]], [OMNI_DOC, OMNI_DOC])
        self.assertEqual(out, [["INCORRECT"], ["CORRECT"]])
        self.assertEqual(len(fake.requests), 3)
        self.assertEqual(fake.requests[-1]["model"], "judge-m")
        self.assertIn("Predicted answer: right", fake.requests[-1]["messages"][0]["content"])

    def test_hle_judge_uses_structured_output_and_scores_yes(self):
        verdict = {"extracted_final_answer": "42", "reasoning": "r", "correct": "yes", "confidence": 80}
        fake = FakeJudge([json.dumps(verdict)])
        self.addCleanup(fake.close)
        with patch.dict(os.environ, fake.env):
            out = judge.judge_hle([["Exact Answer: 42"]], [HLE_DOC])
        self.assertEqual(fake.requests[0]["response_format"]["json_schema"]["name"], "extracted_answer")
        self.assertEqual(judge.hle_results(HLE_DOC, out[0]), {"accuracy": 1, "calibration_error": (0.8, 1)})

    def test_unparseable_grade_fails_loud(self):
        fake = FakeJudge(["maybe"])
        self.addCleanup(fake.close)
        with patch.dict(os.environ, fake.env), self.assertRaisesRegex(RuntimeError, "no grade letter"):
            judge.judge_omniscience([["x"]], [OMNI_DOC])

    def test_missing_judge_settings_fail_before_any_call(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "JUDGE_API_KEY"):
            judge.judge_omniscience([["x"]], [OMNI_DOC])

    def test_provider_preset_supplies_base_url_and_deepseek_model(self):
        env = {"JUDGE_API_KEY": "k", "JUDGE_PROVIDER": "nebius"}
        with patch.dict(os.environ, env, clear=True):
            got = judge._judge_settings()
        self.assertEqual(got["base_url"], "https://api.tokenfactory.nebius.com/v1")
        self.assertTrue(got["model"].startswith("deepseek-ai/"))

    def test_explicit_model_and_url_override_the_provider_preset(self):
        env = {"JUDGE_API_KEY": "k", "JUDGE_PROVIDER": "baseten", "JUDGE_MODEL": "m", "JUDGE_BASE_URL": "http://x/v1/"}
        with patch.dict(os.environ, env, clear=True):
            got = judge._judge_settings()
        self.assertEqual((got["model"], got["base_url"]), ("m", "http://x/v1"))

    def test_provider_without_default_model_needs_judge_model(self):
        with patch.dict(os.environ, {"JUDGE_API_KEY": "k"}, clear=True), self.assertRaisesRegex(RuntimeError, "JUDGE_MODEL"):
            judge._judge_settings()

    def test_unknown_provider_fails_loud(self):
        with patch.dict(os.environ, {"JUDGE_API_KEY": "k", "JUDGE_PROVIDER": "nope"}, clear=True), \
                self.assertRaisesRegex(RuntimeError, "not one of"):
            judge._judge_settings()

    def test_provider_defaults_match_the_catalog_helper(self):
        for provider in ("baseten", "nebius"):
            env = {"JUDGE_API_KEY": "k", "JUDGE_PROVIDER": provider}
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(judge._judge_settings()["model"], judge_model_name(os.environ))

    def test_usage_counts_provider_tokens_and_retries(self):
        fake = FakeJudge(["A", "B"], fail_first=1)
        self.addCleanup(fake.close)
        before = judge.judge_usage()
        with patch.dict(os.environ, fake.env), patch.object(judge.time, "sleep"):
            judge.judge_omniscience([["x"], ["y"]], [OMNI_DOC, OMNI_DOC])
        after = judge.judge_usage()
        self.assertEqual(after["calls"] - before["calls"], 2)
        self.assertEqual(after["retries"] - before["retries"], 1)
        self.assertEqual(after["prompt_tokens"] - before["prompt_tokens"], 200)
        self.assertEqual(after["completion_tokens"] - before["completion_tokens"], 14)

    def test_client_error_is_not_retried(self):
        fake = FakeJudge([])
        self.addCleanup(fake.close)
        env = {**fake.env, "JUDGE_BASE_URL": fake.env["JUDGE_BASE_URL"] + "/missing"}
        with patch.dict(os.environ, env), patch.object(judge.time, "sleep") as sleep, \
                self.assertRaisesRegex(RuntimeError, "judge HTTP 404"):
            judge._chat(judge._judge_settings(), "p", None)
        sleep.assert_not_called()


class PromptTests(unittest.TestCase):
    def test_hle_prompt_variant_follows_answer_type(self):
        self.assertIn("Exact Answer:", judge.hle_text(HLE_DOC))
        self.assertNotIn("Exact Answer:", judge.hle_text({**HLE_DOC, "answer_type": "multipleChoice"}))

    def test_omniscience_prompt_names_domain_and_subtopic(self):
        text = judge.omniscience_text(OMNI_DOC)
        self.assertIn("questions about Finance, and in particular Accounting.", text)
        self.assertTrue(text.endswith("Q?"))


class RoutingTests(unittest.TestCase):
    BENCHMARKS = {
        "gsm8k": {"metric": "exact_match,strict-match"},
        "hle": {"judge": True},
        "aa_omniscience_finance": {"judge": True},
        "renamed": {"task": "judged_task", "judge": True},
        "harness_only": {"task": None, "reason": "agent"},
    }

    def rows(self):
        def row(bid, role):
            return {"ref": bid, "role": role, "eval": [{"benchmark": bid, "tool": "lm-eval"}]}
        return [row("gsm8k", "primary"), row("hle", "secondary"), row("aa_omniscience_finance", "stretch")]

    def test_stretch_runs_only_when_requested(self):
        self.assertEqual(lm_eval_tasks(self.rows(), self.BENCHMARKS)[0], ["gsm8k", "hle"])
        self.assertEqual(lm_eval_tasks(self.rows(), self.BENCHMARKS, ("stretch",))[0], ["aa_omniscience_finance"])

    def test_judged_tasks_resolve_through_task_names(self):
        self.assertEqual(
            judged_tasks(["gsm8k", "hle", "judged_task", "unknown"], self.BENCHMARKS), ["hle", "judged_task"]
        )


if __name__ == "__main__":
    unittest.main()
