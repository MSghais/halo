"""Synthetic template release gates reject stale and incomplete evidence."""

import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from posttrain.synth.config import apply_cli_overrides, load_config
from posttrain.synth.decontam import DOMAIN_BENCHMARKS, build_eval_corpus
from posttrain.synth.export import build_dpo_rows, build_grpo_offline_rows, read_jsonl, write_exports, write_jsonl
from posttrain.synth.generate import main
from posttrain.synth.lengths import TrainingTokenBudget
from posttrain.synth.merge import user_fingerprint
from posttrain.synth.publish import main as publish_main
from posttrain.synth.publish import publish_domain, repo_exists
from posttrain.synth.release import validate_template_release
from posttrain.synth.template import generate_template
from posttrain.synth.writer import RunWriter
from posttrain.tests.test_synth_controller import ScriptedCompleter, build_roles


def build_corpus():
    corpus = build_eval_corpus("physics", injected=[("test", " ".join(f"independent{i}" for i in range(20)))])
    corpus.source = "hub"
    corpus.required_benchmarks = DOMAIN_BENCHMARKS["physics"]
    corpus.loaded_benchmarks = corpus.required_benchmarks
    return corpus


def build_rows(rid="phys-1", question="An object travels in a straight line at a constant speed of 1 m/s for 1 s. What distance does it travel?"):
    train = {"id": rid, "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": "d = vt.\nFinal: 1 m"}]}
    side = {
        "id": rid, "mode": "template", "question": question, "gold": "100 cm",
        "assistant": train["messages"][1]["content"], "sample": 0, "kept": True,
        "source": {"hub": "example/train", "revision": "abc", "split": "train", "license": "apache-2.0"},
        "check": {"method": "final_answer", "ok": True, "verdict": "match", "judge": {"ok": True}},
    }
    return train, side


class TemplateReleaseTests(unittest.TestCase):
    def test_hub_probe_failure_is_not_treated_as_an_empty_repository(self):
        class FakeHub:
            def repo_exists(self, *args, **kwargs):
                raise RuntimeError("network unavailable")

        with self.assertRaisesRegex(RuntimeError, "network unavailable"):
            repo_exists(FakeHub(), "tester/halo-synth-physics")

    def test_publish_command_uses_reviewed_files_without_generating(self):
        train, side = build_rows()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "physics/train.jsonl", [train])
            write_jsonl(root / "physics/sidecar.jsonl", [side])
            with patch("posttrain.synth.publish.publish_domain", return_value={"status": "test"}) as publish:
                self.assertEqual(publish_main(["--domain", "physics", "--out-root", tmp, "--replace"]), 0)
            self.assertEqual(publish.call_args.kwargs["train_path"], root / "physics/train.jsonl")
            self.assertFalse(publish.call_args.kwargs["settings"].append)

    def test_release_recomputes_unit_comparison_and_decontamination(self):
        train, side = build_rows()
        out = validate_template_release("physics", [train], [side], corpus=build_corpus())
        self.assertTrue(out[0]["check"]["program_verified"])
        self.assertTrue(out[0]["check"]["decontam"]["ok"])
        self.assertTrue(out[0]["check"]["decontam"]["complete"])

    def test_uncertified_rows_cannot_publish(self):
        for defect, message in [("judge", "reasoning judge"), ("hinted", "gold-conditioned"),
                                ("gold", "reference-answer conflict"), ("assistant", "matching accepted sidecar")]:
            train, side = build_rows()
            if defect == "judge":
                side["check"].pop("judge")
            elif defect == "hinted":
                side["hinted"] = True
            elif defect == "gold":
                side["gold"] = "1 s"
            else:
                side["assistant"] = "Final: 2 m"
            with self.subTest(defect=defect), self.assertRaisesRegex(ValueError, message):
                validate_template_release("physics", [train], [side], corpus=build_corpus())

    def test_extra_accepted_attempts_are_validated_too(self):
        train, side = build_rows()
        extra = copy.deepcopy(side)
        extra["sample"] = 1
        extra["hinted"] = True
        with self.assertRaisesRegex(ValueError, "gold-conditioned"):
            validate_template_release("physics", [train], [side, extra], corpus=build_corpus())

    def test_attempts_the_filter_removed_are_not_certified_unless_still_in_train(self):
        train, side = build_rows()
        _, removed = build_rows("near-dup", "A different source question.")
        removed["check"]["student"] = {"keep_band": False}
        removed["check"].pop("judge")
        validate_template_release("physics", [train], [side, removed], corpus=build_corpus())
        side["check"]["student"] = {"keep_band": False}
        with self.assertRaisesRegex(ValueError, "student difficulty"):
            validate_template_release("physics", [train], [side, removed], corpus=build_corpus())

    def test_fixture_and_capped_corpora_cannot_certify_publication(self):
        train, side = build_rows()
        for corpus in [build_eval_corpus("physics", injected=[("test", " ".join(f"independent{i}" for i in range(20)))]), replace(build_corpus(), complete=False)]:
            with self.assertRaisesRegex(ValueError, "complete Hub"):
                validate_template_release("physics", [train], [side], corpus=corpus)

    def test_duplicate_markup_and_benchmark_items_are_blocked(self):
        train, side = build_rows()
        duplicate = copy.deepcopy(train)
        duplicate["id"] = "phys-2"
        duplicate["messages"][0]["content"] = "{eq}" + side["question"] + "{/eq}"
        with self.assertRaisesRegex(ValueError, "duplicate question"):
            validate_template_release("physics", [train, duplicate], [side], corpus=build_corpus())
        corpus = build_corpus()
        corpus.index.add("test", 10, side["question"])
        with self.assertRaisesRegex(ValueError, "contaminated"):
            validate_template_release("physics", [train], [side], corpus=corpus)

    def test_bad_hub_rows_block_append_before_local_files_or_uploads_change(self):
        class FakeHub:
            def whoami(self):
                return {"name": "tester"}

            def repo_exists(self, *args, **kwargs):
                return True

            def create_repo(self, *args, **kwargs):
                raise AssertionError("must validate before touching Hub")

        train, side = build_rows()
        old_train, old_side = build_rows("legacy", "A different source question.")
        old_side["check"].pop("judge")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local = root / "local"
            hub = root / "hub"
            write_jsonl(local / "train.jsonl", [train])
            write_jsonl(local / "sidecar.jsonl", [side])
            write_jsonl(hub / "train.jsonl", [old_train])
            write_jsonl(hub / "sidecar.jsonl", [old_side])
            with self.assertRaisesRegex(ValueError, "reasoning judge"):
                publish_domain(
                    domain="physics", mode="template", train_path=local / "train.jsonl",
                    sidecar_path=local / "sidecar.jsonl", settings=load_config().publish,
                    teachers=[], source_note="test", n_kept=1, token="test", api=FakeHub(),
                    download=lambda repo, path: hub / Path(path).name,
                )
            self.assertEqual(read_jsonl(local / "train.jsonl"), [train])

    def test_filtered_groups_do_not_reappear_in_method_exports(self):
        train, good = build_rows()
        bad = copy.deepcopy(good)
        bad["id"] = "bad"
        bad["check"]["decontam"] = {"ok": False}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_exports(root, sidecar_rows=[good, bad], train_rows=[train])
            self.assertEqual({row["id"] for row in read_jsonl(root / "prompts.jsonl")}, {good["id"]})
            self.assertEqual({row["id"] for row in read_jsonl(root / "enriched.jsonl")}, {good["id"]})

    def test_release_preserves_source_conflict_quarantine_in_exports(self):
        train, good = build_rows()
        _, bad = build_rows("conflict", "A different source question with a wrong reference.")
        bad.update(kept=False, gold="2 m")
        bad["check"].update(ok=False, detail="source_gold_conflict")
        checked = validate_template_release("physics", [train], [good, bad], corpus=build_corpus())
        self.assertEqual(checked[1]["check"]["detail"], "source_gold_conflict")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_exports(root, sidecar_rows=checked, train_rows=[train])
            self.assertEqual({row["id"] for row in read_jsonl(root / "prompts.jsonl")}, {good["id"]})

    def test_dpo_rechecks_stored_student_units(self):
        _, side = build_rows()
        side["check"]["student"] = {"rollouts": [
            {"text": "Final: 1 s", "verdict": "match"},
            {"text": "Final: 1 m", "verdict": "match"},
        ]}
        rows = build_dpo_rows([side])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["chosen"][0]["content"], "Final: 1 m")
        self.assertEqual(rows[0]["rejected"][0]["content"], "Final: 1 s")

    def test_grpo_does_not_reward_failed_reasoning_or_length_checks(self):
        _, side = build_rows()
        for reason in ["judge_rejected_after_revise", "training_token_budget"]:
            rejected = copy.deepcopy(side)
            rejected.update(sample=1, kept=False)
            rejected["check"].update(ok=False, detail=reason)
            self.assertEqual(build_grpo_offline_rows([side, rejected])[0]["rewards"], [1.0, 0.0])

    def test_fingerprints_normalize_markup_and_whitespace(self):
        self.assertEqual(user_fingerprint({"question": "{eq}v = d / t{/eq}"}), user_fingerprint({"question": " v  = d / t "}))


class TrainingLengthTests(unittest.TestCase):
    def test_cli_requires_both_tokenizer_and_budget(self):
        with self.assertRaisesRegex(ValueError, "give both"):
            main(["template", "--student-tokenizer", "example/student", "--no-publish"])

    def test_generation_rejects_long_solutions_without_truncating_them(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return " ".join(message["content"] for message in messages)

            def __call__(self, text, **kwargs):
                return {"input_ids": text.split()}

        cfg = apply_cli_overrides(load_config(), n=1, samples=1, no_publish=True, no_judge=True)
        client = ScriptedCompleter(["Use d = vt.\nFinal: 1 m"])
        with tempfile.TemporaryDirectory() as tmp:
            with RunWriter.open("physics", root=Path(tmp)) as writer:
                result = generate_template(
                    domain="physics", cfg=cfg, roles=build_roles(cfg, client), writer=writer,
                    seeds=[{"id": "test", "question": "Find distance.", "gold": "1 m"}],
                    token_budget=TrainingTokenBudget(Tokenizer(), "student", 3),
                )
            self.assertEqual(result["kept"], 0)
            self.assertEqual(read_jsonl(writer.train_path), [])
            attempt = read_jsonl(writer.sidecar_path)[0]
            self.assertEqual(attempt["assistant"], "Use d = vt.\nFinal: 1 m")
            self.assertEqual(attempt["check"]["detail"], "training_token_budget")

    def test_contaminated_seed_is_rejected_before_teacher_calls(self):
        question = " ".join(f"question{i}" for i in range(20))
        corpus = build_eval_corpus("physics", injected=[("test", question)])
        cfg = apply_cli_overrides(load_config(), n=1, no_publish=True)
        client = ScriptedCompleter([])
        with tempfile.TemporaryDirectory() as tmp:
            with RunWriter.open("physics", root=Path(tmp)) as writer:
                result = generate_template(
                    domain="physics", cfg=cfg, roles=build_roles(cfg, client), writer=writer,
                    seeds=[{"id": "test", "question": question, "gold": "1 m"}], corpus=corpus,
                )
            self.assertEqual(result["kept"], 0)
            self.assertEqual(client.calls, [])
            self.assertFalse(read_jsonl(writer.sidecar_path)[0]["check"]["decontam"]["ok"])

    def test_full_conversation_is_counted_without_truncation(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return "user: " + messages[0]["content"] + " assistant: " + messages[1]["content"]

            def __call__(self, text, **kwargs):
                self.kwargs = kwargs
                return {"input_ids": list(range(len(text.split())))}

        tok = Tokenizer()
        budget = TrainingTokenBudget(tok, "student", 5)
        result = budget.check("q", "long derivation Final: 1 m")
        self.assertFalse(result["ok"])
        self.assertGreater(result["tokens"], result["max_tokens"])
        self.assertNotIn("truncation", tok.kwargs)


if __name__ == "__main__":
    unittest.main()
