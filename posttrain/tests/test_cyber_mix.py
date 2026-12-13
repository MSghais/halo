"""Offline checks for Qwen cyber sampling."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrain.scripts import cyber_mix as mix


class CyberMixTest(unittest.TestCase):
    def test_budget_and_duplicate_prompts(self):
        def conversations(name, *_):
            for prompt in ("One", " two ", "Three", "TWO"):
                yield {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": name}]}

        with patch.object(mix, "conversations", conversations):
            budgets = {"cyber_controls": 2, "cyber_attack": 1}
            result = mix.sample(budgets, None, {}, set(), 12)
            self.assertEqual(result, mix.sample(dict(reversed(budgets.items())), None, {}, set(), 12))
            self.assertEqual(len(result[0]), 3)
            self.assertEqual(result[1]["cyber_controls"]["selected"], 2)
            with self.assertRaisesRegex(ValueError, "only 2"):
                mix.sample({**budgets, "cyber_controls": 3}, None, {}, set(), 12)
            for invalid in ({"eval_cyber_knowledge": 1}, {"cyber_attack": 0}):
                with self.assertRaises(ValueError):
                    mix.sample(invalid, None, {}, set(), 12)

    def test_cedar_inventory(self):
        train = {"hf_path": "terminal", "revision": "123", "split": "cyber"}
        source = {
            "hub": "terminal",
            "revision": "123",
            "split": "cyber",
            "license": "Apache-2.0",
            "task_id": "cedar_authorization-1",
        }
        seed = {
            "source": source,
            "pool": "cyber_authorization",
            "question": "Intro\n\npolicy0\nforbid(x) when { true };\n\nEntities\n[]",
        }
        answer = mix.cedar_audit(seed, train)[1]["content"]
        self.assertEqual(json.loads(answer), {"permit": [], "forbid": ["policy0"]})
        self.assertIsNone(mix.cedar_audit(dict(seed, pool="held_out_eval"), train))
        self.assertIsNone(mix.cedar_audit(dict(seed, question="missing policies"), train))
        source["split"] = "test"
        with self.assertRaises(ValueError):
            mix.cedar_audit(seed, train)

    def test_only_reviewed_training_repairs(self):
        catalog = mix.load_catalog()
        train = mix.entry_by_id(catalog, "ultracyber")["train"]
        source = {
            "hub": train["hf_path"],
            "revision": train["revision"],
            "split": "train",
            "license": "mit",
            "task_id": "cyber-fixed-1",
        }
        row = {"source": source, "kept": True, "question": "Review", "assistant": "Fix"}
        approval = mix.digest([{"role": "user", "content": "Review"}, {"role": "assistant", "content": "Fix"}])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "synth/cyber/sidecar.jsonl"
            path.parent.mkdir(parents=True)
            variants = [row, dict(row, assistant="Changed"), dict(row, kept=False)]
            variants.extend(
                dict(row, source=dict(source, **change))
                for change in ({"split": "dev_100"}, {"revision": "old"}, {"task_id": "reproduction"})
            )
            path.write_text("".join(json.dumps(item) + "\n" for item in variants))
            self.assertEqual(len(list(mix.conversations("ultracyber", root, catalog, {approval}))), 1)
            self.assertFalse(list(mix.conversations("ultracyber", root, catalog, set())))
