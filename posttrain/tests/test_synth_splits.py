import json
import tempfile
import unittest
from pathlib import Path

import yaml

from posttrain.synth.export import write_jsonl
from posttrain.synth.splits import (
    MANIFEST,
    _read_local,
    assign_roles,
    build_split_files,
    classify_row,
    load_kept_rows,
    publish_splits,
    write_local,
)

BOILERPLATE = "What does the following Python code return?\nEnd with one line: Final: <literal>"


def row(rid, domain, question, *, answer_type="numeric", gold="42", ok=True, judge=None, **extra):
    side = {"id": rid, "domain": domain, "kept": True, "question": question, "answer_type": answer_type,
            "gold": gold, "check": {"method": "final_answer", "ok": ok}, "topic": "t", "language": "en",
            "source": {"license": "apache-2.0"}, **extra}
    if judge is not None:
        side["controller"] = {"steps": [{"step": "judge", "ok": judge}]}
    train = {"id": rid, "messages": [{"role": "user", "content": question},
                                     {"role": "assistant", "content": f"work\nFinal: {gold}"}]}
    return train, side


def verdict(domain, confidence=0.9, self_contained=True):
    return {"domain": domain, "confidence": confidence, "self_contained": self_contained, "reason": "r"}


class FakeCompleter:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, prompt, **kwargs):
        return self.reply


class FakeHub:
    def __init__(self, existing=()):
        self.existing, self.commits, self.created = list(existing), [], []

    def create_repo(self, repo_id, **kwargs):
        self.created.append((repo_id, kwargs))

    def list_repo_files(self, repo_id, repo_type):
        return self.existing

    def create_commit(self, **kwargs):
        self.commits.append(kwargs)


class SplitsTest(unittest.TestCase):
    def test_classifier_refuses_unknown_label(self):
        self.assertEqual(classify_row(FakeCompleter('{"domain": "audit", "confidence": 1}'), "q")["domain"], "audit")
        with self.assertRaisesRegex(ValueError, "unknown domain"):
            classify_row(FakeCompleter('{"domain": "legal"}'), "q")

    def test_roles_follow_checks_and_classifier(self):
        pairs = [
            row("a", "finance", "Compute the NPV of 100 at 5% for 2 years."),
            row("b", "finance", "Compute a bond price at 3% coupon.", ok=False),
            row("c", "audit", "Record the adjusting entry for prepaid rent.", judge=False),
            row("d", "audit", "Which assertion does a cutoff test address?"),
            row("e", "general_worker", "Send the invoice hold notice.", answer_type="free", gold=""),
        ]
        verdicts = [verdict("finance"), verdict("finance"), verdict("audit"), verdict("finance"), verdict("admin")]
        records = {r["id"]: r for r in assign_roles(pairs, verdicts, eval_fraction=0.999)}
        self.assertEqual(records["a"]["role"], "eval")
        self.assertEqual(records["b"]["role"], "drop")  # failed its generation check
        self.assertEqual(records["c"]["role"], "drop")  # judge rejected
        self.assertEqual(records["d"]["role"], "eval")  # confidently another known domain: relabeled
        self.assertEqual((records["d"]["label"], records["d"]["generated_for"]), ("finance", "audit"))
        self.assertEqual(records["e"]["role"], "train")  # no comparable gold: never eval

    def test_unsure_or_other_verdict_is_not_relabeled(self):
        pairs = [row("a", "audit", "Which assertion does a cutoff test address?"),
                 row("b", "audit", "Which marketing mix element is price?")]
        records = assign_roles(pairs, [verdict("finance", 0.7), verdict("other", 0.99)], 0.999)
        self.assertEqual([(r["label"], r["role"]) for r in records], [("audit", "drop"), ("audit", "drop")])

    def test_not_self_contained_and_low_confidence_stay_out_of_eval(self):
        pairs = [row("a", "cyber_advisory", "What is the CVSS score of WEB-1?"), row("b", "finance", "NPV?")]
        records = assign_roles(pairs, [verdict("cyber", self_contained=False), verdict("finance", 0.4)], 0.999)
        self.assertEqual([r["role"] for r in records], ["train", "drop"])

    def test_shared_group_and_near_duplicates_never_cross(self):
        body = "def f(a):\n    return sorted(a, key=lambda x: (x % 7, -x))[::2] + [len(a) * 3]\n"
        pairs = [
            row("held", "code", f"{BOILERPLATE}\n{body}Call: f([9, 4, 11])", answer_type="python_literal"),
            row("near", "code", f"{BOILERPLATE}\n{body}Call: f([9, 4, 12])", answer_type="python_literal"),
            row("other", "code", f"{BOILERPLATE}\ndef g(s):\n    return s.upper()[1:]\nCall: g('ab')",
                answer_type="python_literal"),
            row("same_src", "insurance", "Clause 4 of the policy?", answer_type="span", doc_id="D1"),
            row("same_src2", "insurance", "Clause 9 of the policy?", answer_type="span", doc_id="D1"),
        ]
        records = assign_roles(pairs, [verdict("code")] * 3 + [verdict("insurance")] * 2, 0.0)
        self.assertTrue(all(r["role"] == "train" for r in records))  # boilerplate alone is no overlap
        records = assign_roles(pairs, [verdict("code")] * 3 + [verdict("insurance")] * 2, 0.999)
        roles = {r["id"]: r["role"] for r in records}
        self.assertEqual(roles["held"], "eval")
        held = {r["source_group"] for r in records if r["role"] == "eval"}
        trained = {r["source_group"] for r in records if r["role"] == "train"}
        self.assertFalse(held & trained)
        # Every eval-eligible row went to eval at this fraction; the group-sharing row did too.
        self.assertEqual(roles["same_src"], roles["same_src2"])

    def test_near_duplicate_train_row_is_dropped(self):
        body = "def f(a):\n    return sorted(a, key=lambda x: (x % 7, -x))[::2] + [len(a) * 3]\n"
        pairs = [
            row("held", "code", f"{BOILERPLATE}\n{body}Call: f([9, 4, 11])", answer_type="python_literal"),
            row("near", "code", f"{BOILERPLATE}\n{body}Call: f([9, 4, 12])", answer_type="free"),
        ]
        roles = {r["id"]: r for r in assign_roles(pairs, [verdict("code")] * 2, 0.999)}
        self.assertEqual(roles["held"]["role"], "eval")
        self.assertEqual((roles["near"]["role"], roles["near"]["drop_reason"]), ("drop", "near_overlap"))

    def test_files_keep_answers_out_of_eval_and_eval_out_of_default(self):
        pairs = [row("a", "finance", "Compute the NPV of 100 at 5% for 2 years."),
                 row("b", "audit", "Record the adjusting entry for prepaid rent.", answer_type="free")]
        records = assign_roles(pairs, [verdict("finance"), verdict("audit")], 0.999)
        files = build_split_files(pairs, records, classifier="x:y", eval_fraction=0.999)
        held = json.loads(files["eval/finance.jsonl"])
        self.assertEqual(held["train_policy"], "never")
        self.assertEqual(held["gold"], "42")
        self.assertNotIn("assistant", [m["role"] for m in held["messages"]])
        self.assertIn("train/audit.jsonl", files)

        hub = FakeHub(existing=["train/stale.jsonl", "eval/finance.jsonl", "README.md"])
        with tempfile.TemporaryDirectory() as tmp:
            write_local(files, Path(tmp))
            publish_splits(hub, "me/halo-synth-domains", _read_local(Path(tmp)), private=True)
            (Path(tmp) / "train/audit.jsonl").write_text("tampered\n")
            with self.assertRaisesRegex(ValueError, "changed after scoring"):
                _read_local(Path(tmp))
        self.assertTrue(hub.created[0][1]["private"])
        ops = {op.path_in_repo: op for op in hub.commits[0]["operations"]}
        self.assertEqual(type(ops["train/stale.jsonl"]).__name__, "CommitOperationDelete")
        self.assertEqual(type(ops["eval/finance.jsonl"]).__name__, "CommitOperationAdd")
        readme = ops["README.md"].path_or_fileobj.decode()
        configs = {c["config_name"]: c for c in yaml.safe_load(readme.split("---")[1])["configs"]}
        default_paths = [p for split in configs["default"]["data_files"] for p in split["path"]]
        self.assertEqual(default_paths, ["train/audit.jsonl"])
        self.assertEqual(configs["eval"]["data_files"][0]["split"], "test")
        self.assertIn("White Circle Halo Competition", readme)
        self.assertIn(MANIFEST, ops)

    def test_training_row_without_sidecar_fails_loud(self):
        train, side = row("a", "finance", "q")
        with tempfile.TemporaryDirectory() as tmp:
            write_jsonl(Path(tmp) / "finance/train.jsonl", [train])
            write_jsonl(Path(tmp) / "finance/sidecar.jsonl", [{**side, "kept": False}])
            with self.assertRaisesRegex(ValueError, "no kept sidecar"):
                load_kept_rows(Path(tmp), ["finance"])


if __name__ == "__main__":
    unittest.main()
