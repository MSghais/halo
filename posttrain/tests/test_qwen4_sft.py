"""Check the Qwen4 recipe and Modal resource selection without launching a job."""

import unittest

from posttrain.experiments import load_eval_spec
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
        self.assertEqual(cfg["per_device_eval_batch_size"], 4)
        self.assertEqual(cfg["per_device_train_batch_size"], 1)
        self.assertEqual(cfg["gradient_accumulation_steps"], 4)
        spec = load_eval_spec(track.dir / "evals" / "cyber.yaml")
        self.assertEqual(spec["batch_size"], "16")
        self.assertTrue(cfg["eval_on_start"])
        self.assertEqual(cfg["eval_strategy"], "epoch")
        self.assertEqual(cfg["tokenizer_subfolder"], "tokenizer-compat")
        self.assertIn("in_proj_b", cfg["lora_target_modules"])
        self.assertEqual(cfg["dataset"], ["posttrain/datasets/out/cyber_heimdall.messages.jsonl"])
        with self.assertRaisesRegex(ValueError, "only"):
            compose_payload(**args, adapter="full")


class CyberExportTest(unittest.TestCase):
    def test_partial_or_stale_export(self):
        import json
        import tempfile
        from pathlib import Path

        from posttrain.datasets.convert import check_full_messages, entry_by_id

        entry = "cyber_heimdall"
        train = entry_by_id(load_catalog(), entry)["train"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / f"{entry}.messages.jsonl"
            path.write_text("{}\n")
            meta = dict(entry_id=entry, hf_path=train["hf_path"], revision=train["revision"],
                        split="train", subset=None, n_requested=None, n_written=1)
            sidecar = path.with_suffix(".meta.json")
            sidecar.write_text(json.dumps(meta))
            check_full_messages(entry, root)
            for change in ({"n_requested": 200}, {"revision": "old"}, {"n_written": 2}):
                sidecar.write_text(json.dumps({**meta, **change}))
                with self.assertRaises(ValueError):
                    check_full_messages(entry, root)
