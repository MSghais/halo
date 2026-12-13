"""Check the Qwen4 recipe and Modal resource selection without launching a job."""

import unittest
from unittest.mock import patch

from posttrain.experiments import load_eval_spec, stack_method_refusal
from posttrain.layout import load_track
from posttrain.scripts.compose_config import apply_train_batch, compose_payload, load_catalog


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
        self.assertEqual((cfg["eval_strategy"], cfg["eval_steps"]), ("steps", 0.25))
        self.assertEqual(cfg["tokenizer_subfolder"], "tokenizer-compat")
        self.assertIn("in_proj_b", cfg["lora_target_modules"])
        self.assertEqual(cfg["dataset"], ["posttrain/datasets/out/cyber_heimdall.messages.jsonl"])
        with self.assertRaisesRegex(ValueError, "only"):
            compose_payload(**args, adapter="full")

    def test_recipe_stage2_keeps_qwen4_model_settings(self):
        student = "qwen4-35b-a3b"
        track = load_track("qwen", student=student)
        catalog = load_catalog()
        export = "posttrain/datasets/out/synth/cyber/kto.jsonl"
        with (
            patch("posttrain.scripts.compose_config.resolve_synth_export", return_value=export),
            patch("posttrain.scripts.compose_config.count_kto_labels", return_value=(10, 2)),
        ):
            kto, _, _ = compose_payload(
                method="kto", domain_id="cyber", student_id=student, teacher_id=None,
                catalog=catalog, track=track, data="synth", adapter="lora",
            )
            grpo, _, _ = compose_payload(
                method="grpo/offline", domain_id="cyber", student_id=student, teacher_id=None,
                catalog=catalog, track=track, data="synth", adapter="lora",
            )
        for cfg in (kto, grpo):
            self.assertEqual(cfg["model_name_or_path"], "Qwen/Qwen4-35B-A3B")
            self.assertTrue(cfg["text_only_model"])
            self.assertEqual(cfg["tokenizer_subfolder"], "tokenizer-compat")
            self.assertEqual(cfg["attn_implementation"], "sdpa")
            self.assertEqual(cfg["moe_balancing"], "none")
            self.assertEqual(cfg["lora_r"], 32)
            self.assertEqual(cfg["lora_alpha"], 64)
            self.assertIn("in_proj_b", cfg["lora_target_modules"])
            self.assertNotIn("conversation_field", cfg)
        self.assertEqual(kto["desirable_weight"], 1.0)
        self.assertEqual(kto["undesirable_weight"], 5.0)
        self.assertIsNone(stack_method_refusal(1, "kto"))
        self.assertIn("kto", stack_method_refusal(1, "sft"))

    def test_assistant_marker_only_on_conversation_methods(self):
        student = "qwen3.5-9b"
        track = load_track("qwen", student=student)
        catalog = load_catalog()
        marker = "<|im_start|>assistant\n"
        export = "posttrain/datasets/out/synth/cyber/placeholder.jsonl"
        with (
            patch("posttrain.scripts.compose_config.resolve_synth_export", return_value=export),
            patch("posttrain.scripts.compose_config.count_kto_labels", return_value=(10, 2)),
        ):
            sft, _, _ = compose_payload(
                method="sft", domain_id="cyber", student_id=student, teacher_id=None,
                catalog=catalog, track=track, adapter="full",
            )
            distill, _, _ = compose_payload(
                method="teacher-distill", domain_id="cyber", student_id="qwen3.5-4b",
                teacher_id=student, catalog=catalog, track=track, adapter="lora",
            )
            preference = [
                compose_payload(
                    method=method, domain_id="cyber", student_id=student, teacher_id=None,
                    catalog=catalog, track=track, adapter="full",
                )[0]
                for method in ("dpo", "kto", "grpo/offline")
            ]
        self.assertEqual(sft["assistant_message_template"], marker)
        self.assertEqual(distill["assistant_message_template"], marker)
        for cfg in preference:
            self.assertNotIn("assistant_message_template", cfg)


class TrainBatchTest(unittest.TestCase):
    def test_student_train_batch_applies_per_method_then_spreads(self):
        student = "ministral3-8b-instruct"
        track = load_track("mistral", student=student)
        args = dict(domain_id="math", student_id=student, teacher_id=None, catalog=load_catalog(), track=track)
        sft, _, _ = compose_payload(method="sft", **args)
        self.assertEqual((sft["per_device_train_batch_size"], sft["gradient_accumulation_steps"]), (4, 1))
        two_gpus, _, _ = compose_payload(method="sft", gpus=2, **args)
        self.assertEqual((two_gpus["per_device_train_batch_size"], two_gpus["gradient_accumulation_steps"]), (2, 1))
        dpo = {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 4}
        apply_train_batch(dpo, {"train_batch": {"sft": {"per_device_train_batch_size": 4}}}, "dpo")
        self.assertEqual(dpo, {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 4})
        with self.assertRaisesRegex(ValueError, "divides neither"):
            compose_payload(method="sft", gpus=3, **args)
        with self.assertRaisesRegex(ValueError, "train_batch.sft"):
            apply_train_batch({}, {"train_batch": {"sft": {"learning_rate": 1e-4}}}, "sft")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            apply_train_batch({}, {"train_batch": {"sft": {"gradient_accumulation_steps": 0}}}, "sft")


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


class CyberPreferenceExportTest(unittest.TestCase):
    def test_cyber_export_sums_subdomain_sidecars(self):
        import json
        import tempfile
        from pathlib import Path

        from posttrain.synth.export import CYBER_PREFERENCE_DOMAINS, export_cyber_preferences

        def attempt(rid, sample, assistant, ok):
            return {
                "id": rid, "sample": sample, "question": "which control?",
                "gold": "AC-1", "assistant": assistant, "kept": ok,
                "check": {"ok": ok}, "domain": "cyber_cve",
            }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, name in enumerate(CYBER_PREFERENCE_DOMAINS):
                folder = root / name
                folder.mkdir()
                rows = [
                    attempt(f"{name}-1", 0, "Final: no", False),
                    attempt(f"{name}-1", 1, "Final: AC-1", True),
                ]
                if index == 0:
                    rows.append(attempt(f"{name}-2", 0, "Final: AC-1", True))
                (folder / "sidecar.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows)
                )
            summary = export_cyber_preferences(root)
            self.assertEqual(summary["folders"]["cyber_cve"]["kto_true"], 2)
            self.assertEqual(summary["folders"]["cyber_cve"]["kto_false"], 1)
            self.assertEqual(summary["folders"]["cyber_cve"]["grpo_groups"], 1)
            self.assertEqual(summary["folders"]["cyber_attack"]["grpo_groups"], 1)
            kto = (root / "cyber" / "kto.jsonl").read_text().strip().splitlines()
            grpo = (root / "cyber" / "grpo_offline.jsonl").read_text().strip().splitlines()
            self.assertEqual(len(kto), 9)
            self.assertEqual(len(grpo), 4)
            self.assertEqual(summary["exports"]["kto"]["n_true"], 5)
            self.assertEqual(summary["exports"]["kto"]["n_false"], 4)
