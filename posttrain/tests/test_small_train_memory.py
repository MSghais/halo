"""Training weights are released between eval and the next load, and the bf16 copy is not loaded for a loss-only cell."""

import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "small_train"))

import train_core  # noqa: E402


class MergedCopyTests(unittest.TestCase):
    def test_loss_only_cell_does_not_load_a_second_copy(self):
        self.assertFalse(train_core.needs_merged_model({"save_model": False}, False))
        self.assertFalse(train_core.needs_merged_model({}, False))

    def test_lm_eval_or_save_still_merges(self):
        self.assertTrue(train_core.needs_merged_model({"save_model": False}, True))
        self.assertTrue(train_core.needs_merged_model({"save_model": True}, False))


class EvalProgressTests(unittest.TestCase):
    def test_tqdm_writes_a_log_line_instead_of_a_bar(self):
        from tqdm import tqdm

        lines = []
        with unittest.mock.patch.object(train_core.catalog_data, "log", lines.append):
            bar = train_core.logging_tqdm(tqdm, "sciq", min_interval=0)(
                total=4, desc="Running generate_until requests")
            bar.update(2)
            bar.update(2)
            walked = list(train_core.logging_tqdm(tqdm, "sciq", min_interval=0)(
                range(2), desc="Tokenizing inputs"))
        self.assertEqual(walked, [0, 1])
        self.assertTrue(any("sciq: Running generate_until requests 0/4" in line for line in lines))
        self.assertTrue(any("sciq: Running generate_until requests 4/4" in line for line in lines))
        self.assertTrue(any("sciq: Tokenizing inputs 2/2" in line for line in lines))


class BaselineSpecTests(unittest.TestCase):
    def test_dataset_roster_does_not_replace_the_student(self):
        seen = {}

        def fake_tokenizer(spec):
            seen["path"] = spec.get("model_name_or_path")
            raise RuntimeError("stop after tokenizer")

        with unittest.mock.patch.object(train_core, "load_tokenizer", fake_tokenizer):
            with self.assertRaisesRegex(RuntimeError, "stop after tokenizer"):
                train_core.baseline(
                    "qwen2.5-0.5b", ["secqa_v2"], limit=1, batch_size=1, seed=0,
                    runs_dir=Path("/tmp/small-train-baseline-spec"),
                )
        self.assertEqual(seen["path"], "Qwen/Qwen2.5-0.5B-Instruct")


class EvalOnlySummaryTests(unittest.TestCase):
    def test_eval_only_result_has_no_loss_to_format(self):
        import cells

        text = cells.short({
            "status": "ok",
            "config": {"run_id": "cyber-cell"},
            "lm_eval": {"tasks": {"secqa_v2": {"metric": "acc", "base": 0.4, "tuned": None}}},
        })
        self.assertIn("eval only", text)
        self.assertIn("secqa_v2 0.400", text)


class ReleaseTests(unittest.TestCase):
    def test_a_second_model_does_not_keep_the_first(self):
        import torch
        from torch import nn

        if not torch.cuda.is_available():
            self.skipTest("needs CUDA")
        torch.cuda.empty_cache()
        train_core._cuda_gc()
        baseline = torch.cuda.memory_allocated()

        def park(gpu, module):
            # The only surviving reference is the holder, as after a cell returns.
            gpu["model"] = module

        gpu = {"model": None, "trainer": None}
        park(gpu, nn.Linear(8192, 8192, bias=False).cuda())
        held = torch.cuda.memory_allocated()
        self.assertGreater(held, baseline + 200 * 2**20)
        train_core.release_gpu(gpu)
        self.assertIsNone(gpu["model"])
        released = torch.cuda.memory_allocated()
        self.assertLess(released, baseline + 8 * 2**20)
        park(gpu, nn.Linear(8192, 8192, bias=False).cuda())
        self.assertLess(torch.cuda.memory_allocated(), held + 8 * 2**20)
        train_core.release_gpu(gpu)
        self.assertLess(torch.cuda.memory_allocated(), baseline + 8 * 2**20)


if __name__ == "__main__":
    unittest.main()
