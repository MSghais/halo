"""Teacher fan-out: every teacher on every seed, reasoning traces, judge scores, re-runs and the comparison export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from posttrain.providers.client import ChatReply, message_text, message_thinking
from posttrain.synth.config import apply_cli_overrides, load_config, resolve_fanout_teachers, resolve_roles
from posttrain.synth.controller import gate_template_fanout
from posttrain.synth.export import build_grpo_offline_rows, build_teacher_compare_rows, write_exports
from posttrain.synth.merge import merge_train_and_sidecar
from posttrain.synth.teachers import RoleClients
from posttrain.synth.template import generate_template
from posttrain.synth.writer import RunWriter

QUESTION = "Which method reviews the archived account status report? A) interview B) examine C) test"
SUPPORTED = '{"verdict": "supported", "reason": "steps reach the answer", "score": 4}'


class Scripted:
    """A completer that replays fixed replies and, like ChatClient, returns a reasoning trace."""

    def __init__(self, replies: list[str], thinking: str = ""):
        self.replies = list(replies)
        self.thinking = thinking
        self.calls: list[list[dict]] = []

    def complete(self, prompt, **kwargs):
        return self.complete_reply(prompt, **kwargs).text

    def complete_reply(self, prompt, **kwargs):
        self.calls.append(prompt)
        if not self.replies:
            raise AssertionError("unexpected extra model call")
        return ChatReply(text=self.replies.pop(0), thinking=self.thinking)


def fanout_cfg(**overrides):
    base = {
        "model": "deepseek-v4-flash",
        "teacher_pool": ["deepseek-v4-flash", "kimi-k3.1-pro"],
        "judge_model": "glm-5.4",
        "n": 5,
        "samples": 2,
        "no_publish": True,
        "no_critic_revise": True,
        "teacher_fanout": True,
    }
    return apply_cli_overrides(load_config(), **{**base, **overrides})


def build_roles(cfg, primary, judge) -> RoleClients:
    return RoleClients(
        specs=resolve_roles(cfg),
        clients=dict.fromkeys(("question", "reasoning", "answer"), primary),
        temperature=0.4,
        max_tokens=128,
        decision_specs={"judge": cfg.model(cfg.decisions.calls["judge"].model)},
        decision_clients={"judge": judge},
        decisions=cfg.decisions,
    )


class ProviderThinkingTests(unittest.TestCase):
    def test_reasoning_trace_is_kept_beside_the_reply(self):
        message = {"content": "Final: B", "reasoning_content": "AC-2 evidence is a report, so examine."}
        self.assertEqual(message_text(message), "Final: B")
        self.assertEqual(message_thinking(message), "AC-2 evidence is a report, so examine.")

    def test_reasoning_that_is_the_reply_is_not_counted_twice(self):
        message = {"content": "", "reasoning": "Final: B"}
        self.assertEqual(message_text(message), "Final: B")
        self.assertEqual(message_thinking(message), "")


class FanoutConfigTests(unittest.TestCase):
    def test_judge_inside_the_pool_is_refused(self):
        cfg = fanout_cfg(teacher_pool=["deepseek-v4-flash", "glm-5.4"])
        with self.assertRaisesRegex(ValueError, "grade its own answers"):
            resolve_fanout_teachers(cfg)

    def test_single_teacher_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least two teachers"):
            resolve_fanout_teachers(fanout_cfg(teacher_pool=["deepseek-v4-flash"]))

    def test_pool_order_is_primary_first(self):
        self.assertEqual([s.name for s in resolve_fanout_teachers(fanout_cfg())], ["deepseek-v4-flash", "kimi-k3.1-pro"])


class FanoutGateTests(unittest.TestCase):
    def run_gate(self, primary_replies, second_replies, judge_replies):
        cfg = fanout_cfg()
        primary = Scripted(primary_replies, thinking="primary thinks")
        second = Scripted(second_replies)
        judge = Scripted(judge_replies)
        opened = []

        def factory(spec, provider):
            opened.append(spec.name)
            return second

        attempts = gate_template_fanout(
            build_roles(cfg, primary, judge), cfg=cfg, question=QUESTION, gold="B",
            domain="cyber_assessment", factory=factory,
        )
        return attempts, opened, judge

    def test_every_teacher_answers_every_sample_and_is_judged(self):
        attempts, opened, judge = self.run_gate(
            ["Report evidence is examined.\nFinal: B", "Examine the report.\nFinal: B"],
            ["Ask the owner.\nFinal: A", "Run a test.\nFinal: C"],
            [SUPPORTED, SUPPORTED],
        )
        self.assertEqual(opened, ["kimi-k3.1-pro"])
        self.assertEqual(
            [(a["teacher"], a["teacher_sample"]) for a in attempts],
            [("deepseek-v4-flash", 0), ("deepseek-v4-flash", 1), ("kimi-k3.1-pro", 0), ("kimi-k3.1-pro", 1)],
        )
        self.assertEqual([a["check"]["ok"] for a in attempts], [True, True, False, False])
        self.assertEqual([a["check"]["judge"]["score"] for a in attempts[:2]], [4, 4])
        # One teacher matched the gold, so the other's misses are its own, not a bad gold.
        self.assertEqual({a["check"]["detail"] for a in attempts[2:]}, {"teacher_gold_mismatch"})
        self.assertEqual(attempts[0]["teachers"]["reasoning"]["thinking"], "primary thinks")
        self.assertNotIn("thinking", attempts[2]["teachers"]["reasoning"])
        # The judge sees only the gold-matching attempts and is asked for a score.
        self.assertEqual(len(judge.calls), 2)

    def test_no_teacher_matching_keeps_the_gold_conflict(self):
        attempts, _, _ = self.run_gate(
            ["Final: A", "Final: C"], ["Final: A", "Final: C"], []
        )
        self.assertEqual({a["check"]["detail"] for a in attempts}, {"source_gold_conflict"})


class FanoutGenerateTests(unittest.TestCase):
    def generate(self, root: Path, *, rerun_known: bool):
        cfg = fanout_cfg(samples=1, rerun_known=True if rerun_known else None)
        primary = Scripted(["Report evidence is examined.\nFinal: B"], thinking="report → examine")
        second = Scripted(["Ask the owner.\nFinal: A"])
        roles = build_roles(cfg, primary, Scripted([SUPPORTED]))
        seeds = [{"id": "cyas-1", "question": QUESTION, "gold": "B",
                  "source": {"hub": "test", "license": "us-gov-public-domain"}}]
        known = root / "known.jsonl"
        known.write_text(json.dumps({"id": "cyas-1", "question": QUESTION, "sample": 0, "kept": True}) + "\n")
        out = RunWriter.open("cyber_assessment", root=root)
        with out:
            summary = generate_template(
                domain="cyber_assessment", cfg=cfg, roles=roles, writer=out, seeds=seeds,
                known_paths=[known], factory=lambda spec, provider: second,
            )
        side = [json.loads(line) for line in out.sidecar_path.read_text().splitlines() if line]
        train = [json.loads(line) for line in out.train_path.read_text().splitlines() if line]
        return summary, side, train

    def test_known_seed_is_skipped_without_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary, side, train = self.generate(Path(tmp), rerun_known=False)
        self.assertEqual((summary["attempted"], side, train), (0, [], []))

    def test_rerun_writes_every_attempt_and_one_train_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary, side, train = self.generate(Path(tmp), rerun_known=True)
        self.assertEqual(summary["attempted"], 2)
        self.assertEqual([(r["teacher"], r["sample"], r["kept"]) for r in side],
                         [("deepseek-v4-flash", 0, True), ("kimi-k3.1-pro", 1, False)])
        self.assertEqual(side[0]["thinking"], "report → examine")
        self.assertEqual(len(train), 1)
        self.assertEqual(train[0]["messages"][1]["content"], side[0]["assistant"])
        self.assertEqual(set(summary["teachers"]), {"deepseek-v4-flash", "kimi-k3.1-pro", "glm-5.4"})


def attempt(teacher, teacher_sample, sample, final, *, ok, score=None):
    return {
        "id": "cyas-1", "mode": "template", "domain": "cyber_assessment", "question": QUESTION, "gold": "B",
        "teacher": teacher, "teacher_sample": teacher_sample, "sample": sample, "kept": ok,
        "assistant": f"Steps for {teacher}.\nFinal: {final}",
        "check": {"method": "final_answer", "ok": ok, "verdict": "match" if final == "B" else "mismatch",
                  "detail": None if ok else "teacher_gold_mismatch",
                  **({"judge": {"ok": True, "score": score}} if score is not None else {})},
    }


class FanoutExportTests(unittest.TestCase):
    def setUp(self):
        self.side = [
            attempt("deepseek-v4-flash", 0, 0, "B", ok=True, score=5),
            attempt("deepseek-v4-flash", 1, 1, "B", ok=True, score=3),
            attempt("kimi-k3.1-pro", 0, 2, "A", ok=False),
            attempt("kimi-k3.1-pro", 1, 3, "B", ok=True, score=4),
        ]

    def test_compare_row_scores_each_teacher(self):
        (row,) = build_teacher_compare_rows(self.side)
        ds, kimi = row["teachers"]["deepseek-v4-flash"], row["teachers"]["kimi-k3.1-pro"]
        self.assertEqual((ds["gold_match"], ds["kept"], ds["mean_judge_score"]), (2, 2, 4.0))
        self.assertEqual((kimi["gold_match"], kimi["finals"], kimi["judge_scores"]), (1, ["A", "B"], [None, 4]))
        self.assertFalse(row["agreement"])

    def test_legacy_rows_make_no_compare_rows(self):
        legacy = [{k: v for k, v in r.items() if k not in ("teacher", "teacher_sample")} for r in self.side]
        self.assertEqual(build_teacher_compare_rows(legacy), [])

    def test_cross_teacher_mismatch_feeds_grpo(self):
        (row,) = build_grpo_offline_rows(self.side)
        self.assertEqual(row["rewards"], [1.0, 1.0, 0.0, 1.0])

    def test_gold_conflict_still_blocks_the_seed(self):
        conflict = [{**r, "check": {**r["check"], "detail": "source_gold_conflict"}} if r["teacher"] == "kimi-k3.1-pro" else r
                    for r in self.side]
        with tempfile.TemporaryDirectory() as tmp:
            kept = write_exports(Path(tmp), sidecar_rows=self.side, train_rows=[])
            blocked = write_exports(Path(tmp), sidecar_rows=conflict, train_rows=[])
        self.assertEqual(kept["exports"]["grpo_offline"]["rows"], 1)
        self.assertEqual(blocked["exports"]["grpo_offline"]["rows"], 0)

    def test_write_exports_reports_teacher_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = write_exports(Path(tmp), sidecar_rows=self.side, train_rows=[])
        totals = summary["exports"]["teacher_compare"]["teachers"]
        self.assertEqual(totals["kimi-k3.1-pro"]["gold_match"], 1)
        self.assertEqual(summary["exports"]["teacher_compare"]["rows"], 1)


class FanoutMergeTests(unittest.TestCase):
    def test_rerun_attempts_append_beside_the_original_sample(self):
        original = {"id": "cyas-1", "question": QUESTION, "sample": 0, "kept": True}
        rerun = [attempt("deepseek-v4-flash", 0, 0, "B", ok=True), attempt("kimi-k3.1-pro", 0, 1, "A", ok=False)]
        merged = merge_train_and_sidecar(
            existing_train=[], existing_sidecar=[original], new_train=[], new_sidecar=rerun
        )
        self.assertEqual(merged["sidecar_stats"]["appended"], 2)
        again = merge_train_and_sidecar(
            existing_train=[], existing_sidecar=merged["sidecar"], new_train=[], new_sidecar=rerun
        )
        self.assertEqual(again["sidecar_stats"]["skipped_dupes"], 2)


if __name__ == "__main__":
    unittest.main()
