"""Training weights are released between eval and the next load, and the bf16 copy is not loaded for a loss-only cell."""

import sys
import unittest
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
