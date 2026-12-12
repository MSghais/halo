"""Check the Qwen4 recipe and Modal resource selection without launching a job."""

import unittest

from posttrain.layout import load_track
from posttrain.scripts.compose_config import compose_payload, load_catalog


class Qwen4SftTest(unittest.TestCase):
    def test_cyber_lora(self):
        student = "qwen4-35b-a3b"
        track = load_track("qwen", student=student)
        self.assertEqual(track.gpu, "B200")
        self.assertTrue(track.halo_image.endswith("blackwell-1.3.1"))
        self.assertEqual(load_track("qwen", student="qwen3.5-9b").gpu, "H100")
        args = dict(method="sft", domain_id="cyber", student_id=student,
                    teacher_id=None, catalog=load_catalog(), track=track)
        cfg, _, _ = compose_payload(**args)
        self.assertEqual(cfg["model_name_or_path"], "Qwen/Qwen4-35B-A3B")
        self.assertTrue(cfg["text_only_model"])
        self.assertTrue(cfg["eval_on_start"])
        self.assertEqual(cfg["eval_strategy"], "epoch")
        self.assertEqual(cfg["tokenizer_subfolder"], "tokenizer-compat")
        self.assertIn("in_proj_b", cfg["lora_target_modules"])
        self.assertEqual(cfg["dataset"], ["posttrain/datasets/out/cyber_heimdall.messages.jsonl"])
        with self.assertRaisesRegex(ValueError, "only"):
            compose_payload(**args, adapter="full")
