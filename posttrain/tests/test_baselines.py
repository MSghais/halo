"""Exercise the shared baseline runner with local files and no model or Modal jobs."""

import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from posttrain.baselines import task_files


def scores(tasks):
    return {
        "results": {task: {"acc,none": 1.0} for task in tasks},
        "n-samples": {task: {"effective": 1, "original": 1} for task in tasks},
        "samples": {task: [{"doc_id": 0, "prompt_hash": task, "arguments": [["question", " A"]],
                            "resps": [[[-1.0, True]]]}] for task in tasks},
    }


class Baselines(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, POSTTRAIN_TRACK="mistral", POSTTRAIN_STUDENT=""):
            release_app = importlib.import_module('posttrain.modal.release_app')
        self.app = release_app
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(sys.modules, lm_eval=SimpleNamespace(__version__="test")))
        self.score = Mock(side_effect=lambda *args, **kwargs: scores(args[5]))
        self.enterContext(patch.multiple(release_app, RUNS_PATH=root, runs_vol=Mock(),
                                         hf_cache_vol=Mock(), _score_tasks=self.score))

    def run_eval(self, tasks, **kwargs):
        return self.app._evaluate(model="org/model", model_revision="a" * 40, tasks=tasks, **kwargs)

    def test_partial_then_full_hit_across_domains(self):
        self.run_eval("gsm8k")
        self.assertIsNone(self.run_eval("gsm8k,cti_mcq", cache_only=True))
        result = self.run_eval("gsm8k,cti_mcq")
        self.assertEqual(self.score.call_args.args[5], ["cti_mcq"])
        self.assertEqual(result["cache"]["evaluated"], ["cti_mcq"])
        self.assertEqual(set(result["tasks"]), {"cti_mcq", "gsm8k"})
        full = self.run_eval("cti_mcq,gsm8k", cache_only=True)
        self.assertTrue(full["cache"]["hit"])
        self.assertEqual(full["sample_fingerprints"], result["sample_fingerprints"])
        self.assertEqual(self.score.call_count, 2)
        for task in full["tasks"]:
            self.assertTrue((Path(full["path"]) / f"samples_{task}.jsonl").is_file())

    def test_incompatible_and_forced_runs(self):
        self.run_eval("gsm8k")
        for changed in ({"batch_size": "4"}, {"seed": 1}, {"limit": 1}, {"apply_chat_template": False}):
            self.assertIsNone(self.run_eval("gsm8k", cache_only=True, **changed))
        self.run_eval("gsm8k", reuse_baseline=False)
        self.assertEqual(self.score.call_count, 2)
        self.assertFalse(self.score.call_args.args[-1].responses)

    def test_corrupt_sample_recomputes_only_affected_task(self):
        result = self.run_eval("gsm8k,cti_mcq")
        sample = Path(result["path"]) / "samples_gsm8k.jsonl"
        row = json.loads(sample.read_text())
        row["resps"] = []
        sample.write_text(json.dumps(row))
        self.run_eval("gsm8k,cti_mcq")
        self.assertEqual(self.score.call_args.args[5], ["gsm8k"])

    def test_limit_change_primes_only_compatible_requests(self):
        self.run_eval("gsm8k", limit=1)
        self.run_eval("gsm8k", limit=2)
        cache = self.score.call_args.args[-1]
        self.assertEqual(list(cache.responses), ["gsm8k"])
        self.assertFalse(cache.hits)
        self.run_eval("gsm8k", limit=3, seed=7)
        self.assertFalse(self.score.call_args.args[-1].responses)

    def test_per_task_limits_use_separate_index_files(self):
        limits = {"gsm8k": 10, "cti_mcq": 20}
        result = self.run_eval("gsm8k,cti_mcq", task_limits=limits)
        self.assertEqual(result["task_limits"], limits)
        self.assertEqual(result["limit"], 20)
        root = Path(result["path"]).parents[1]
        indexes = list((root / "cache" / "v2").glob("*/*.json"))
        stems = {path.name for path in indexes}
        self.assertEqual(stems, {"10.json", "20.json"})
        hit = self.run_eval("gsm8k,cti_mcq", task_limits=limits, cache_only=True)
        self.assertTrue(hit["cache"]["hit"])
        self.assertIsNone(self.run_eval(
            "gsm8k,cti_mcq", task_limits={"gsm8k": 10, "cti_mcq": 5}, cache_only=True,
        ))

    @unittest.skipUnless(importlib.util.find_spec("lm_eval"), "requires lm-eval")
    def test_replay_exact_requests_only(self):
        self.run_eval("gsm8k", limit=1)
        self.run_eval("gsm8k", limit=2)
        cache = self.score.call_args.args[-1]
        with patch.dict(sys.modules):
            del sys.modules["lm_eval"]
            model = importlib.import_module("lm_eval.api.model")
            with tempfile.TemporaryDirectory() as tmp:
                cache.seed_responses(tmp + "/requests")
                lm = Mock()
                lm.loglikelihood.return_value = [(-2.0, False)]
                replay = model.CachingLM(lm, tmp + "/requests_rank0.db")
                try:
                    old = SimpleNamespace(args=["question", " A"])
                    new = SimpleNamespace(args=["changed", " A"])
                    self.assertEqual(replay.loglikelihood([old, new]), [(-1.0, True), (-2.0, False)])
                    lm.loglikelihood.assert_called_once_with([new])
                finally:
                    replay.dbdict.close()

    def test_local_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            domain = root / "example"
            domain.mkdir()
            (domain / "a.yaml").write_text("include: base\n")
            (domain / "base").write_text("doc_to_text: !function utils.text\ntest: hub/tasks/example/a.jsonl")
            for name in ("utils.py", "a.jsonl", "b.yaml"):
                (domain / name).write_text("v1")
            original = task_files("a", root)
            (domain / "b.yaml").write_text("v2")
            self.assertEqual(task_files("a", root), original)
            for name in ("utils.py", "a.jsonl", "base"):
                (domain / name).write_text("v2")
                self.assertNotEqual(task_files("a", root), original)
                (domain / name).write_bytes(original[f"example/{name}"])
