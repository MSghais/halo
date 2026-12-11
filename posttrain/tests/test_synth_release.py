"""Synthetic template release gates reject stale and incomplete evidence."""

import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from posttrain.synth.config import load_config
from posttrain.synth.decontam import DOMAIN_BENCHMARKS, build_eval_corpus
from posttrain.synth.export import read_jsonl, write_exports, write_jsonl
from posttrain.synth.lengths import TrainingTokenBudget
from posttrain.synth.merge import user_fingerprint
from posttrain.synth.publish import publish_domain
from posttrain.synth.release import validate_template_release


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

    def test_fingerprints_normalize_markup_and_whitespace(self):
        self.assertEqual(user_fingerprint({"question": "{eq}v = d / t{/eq}"}), user_fingerprint({"question": " v  = d / t "}))


class TrainingLengthTests(unittest.TestCase):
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
