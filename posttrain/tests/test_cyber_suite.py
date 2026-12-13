import json
import math
import unittest

import yaml

from posttrain.experiments import heldout_loss
from posttrain.hub.cyber_suite import MANIFEST, check_training, suite_files
from posttrain.hub.tasks.cyber.heldout import cases
from posttrain.hub.tasks.cyber.metrics import paired_metrics
from posttrain.hub.tasks.cyber.scenarios import build_cases
from posttrain.synth.publish import family_card


class CyberSuiteTests(unittest.TestCase):
    def test_isolation(self):
        files = suite_files()
        manifest = json.loads(files[MANIFEST])
        card = family_card(family="cyber", subsets=[dict(subset="controls", domain="cyber")],
                           card_license="other", evaluation=manifest)
        configs = {entry["config_name"]: entry["data_files"] for entry in yaml.safe_load(card.split("---")[1])["configs"]}
        self.assertEqual(configs["default"], [{"split": "train", "path": ["controls/train.jsonl"]}])
        for name, sizes in [("cyber_eval", {"validation": 32, "test": 160}),
                            ("cyber_eval_agent", {"validation": 4, "test": 16})]:
            self.assertEqual({s["split"]: sum(len(files[p].splitlines()) for p in s["path"])
                              for s in configs[name]}, sizes)
        sample = build_cases()[0]
        with self.assertRaises(ValueError):
            check_training([sample])
        with self.assertRaisesRegex(ValueError, "contamination"):
            check_training([{"messages": [{"role": "user", "content": sample["question"]}]}])

    def test_choice_scores(self):
        docs = list(cases()["validation"])
        a = docs[0]
        b = next(d for d in docs[1:] if d["pair_id"] == a["pair_id"])
        self.assertNotIn("explanation", a)
        samples = [{"doc": doc, "filtered_resps": [(-1000, False)] * 4} for doc in (a, b)]
        metrics = paired_metrics(samples)
        self.assertAlmostEqual(metrics["choice_nll,none"]["value"], math.log(4))
        self.assertEqual(metrics["pair_acc,none"]["value"], 0)
        self.assertNotIn("pair_acc,none", paired_metrics(samples[:1]))
        for sample in samples:
            sample["filtered_resps"][sample["doc"]["answer"]] = (0, True)
        self.assertEqual(paired_metrics(samples)["pair_acc,none"]["value"], 1)
        samples[0]["filtered_resps"][0] = (math.nan, False)
        with self.assertRaises(ValueError):
            paired_metrics(samples)

    def test_last_loss(self):
        rows = [dict(step=0, eval_loss=2), dict(step=96, eval_loss=1)]
        self.assertFalse(heldout_loss(rows, 100)["final_checkpoint_evaluated"])
        self.assertTrue(heldout_loss(rows, 96)["final_checkpoint_evaluated"])
        for loss in [math.inf, math.nan, -1]:
            with self.assertRaises(ValueError):
                heldout_loss(rows + [dict(step=100, eval_loss=loss)], 100)
