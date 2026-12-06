"""Base-model scores are evaluated once per task and setting, then read back; a cell always gets tasks."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "small_train"))

import data  # noqa: E402
import train_core  # noqa: E402

SPEC = {"model_name_or_path": "org/tiny", "chat_template": None}


def score(task):
    return {task: {"metric": "acc,none", "value": 0.5, "metrics": {"acc,none": 0.5}}}


class BaselineCacheTests(unittest.TestCase):
    def setUp(self):
        self.runs = Path(tempfile.mkdtemp())
        self.evaluated = []

        def fake_eval(model, tok, tasks, **kwargs):
            self.evaluated += tasks
            return {} if tasks == ["broken"] else score(tasks[0])

        stub = types.ModuleType("lm_eval")
        stub.__version__ = "0.4.13"
        self.patches = [
            patch.dict(sys.modules, {"lm_eval": stub}),
            patch.object(train_core, "student_spec", return_value=("tiny", SPEC)),
            patch.object(train_core, "load_tokenizer"), patch.object(train_core, "load_model"),
            patch.object(train_core, "_cuda_gc"), patch.object(train_core, "lm_eval_model", side_effect=fake_eval),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()

    def base(self, tasks, seed=0):
        return train_core.baseline("tiny", tasks, limit=50, batch_size=8, seed=seed, runs_dir=self.runs)

    def test_only_missing_tasks_are_evaluated(self):
        self.assertEqual(self.base(["gsm8k"]), score("gsm8k"))
        self.assertEqual(self.base(["gsm8k", "ifeval"]), {**score("gsm8k"), **score("ifeval")})
        self.assertEqual(self.evaluated, ["gsm8k", "ifeval"])
        self.base(["ifeval", "gsm8k"])
        self.assertEqual(self.evaluated, ["gsm8k", "ifeval"])

    def test_other_settings_and_failed_tasks_are_evaluated_again(self):
        self.base(["gsm8k"])
        self.base(["gsm8k"], seed=1)
        self.base(["broken"])
        self.base(["broken"])
        self.assertEqual(self.evaluated, ["gsm8k", "gsm8k", "broken", "broken"])


class CellTaskTests(unittest.TestCase):
    def test_sources_alone_get_their_domain_benchmarks_then_extra_tasks(self):
        sources = data.sources_by_ids(["math_gsm8k_train"])
        tasks, skipped = data.cell_tasks(None, sources, extra=["arc_easy"])
        self.assertEqual(tasks[0], "gsm8k")
        self.assertEqual(tasks[-1], "arc_easy")
        self.assertTrue(any("math_500" in reason for reason in skipped))
        self.assertEqual(data.cell_tasks("math", sources, ["ifeval"])[0], ["ifeval"])


if __name__ == "__main__":
    unittest.main()
