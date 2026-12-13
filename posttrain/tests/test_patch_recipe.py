"""patch_recipe applies Halo knobs and returns a launch variant slug."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

from posttrain.scripts.patch_recipe import patch_recipe


class PatchRecipeTests(unittest.TestCase):
    def _write(self, body: dict) -> Path:
        path = Path(self._dir.name) / "recipe.yaml"
        path.write_text("# composed\n" + yaml.safe_dump(body), encoding="utf-8")
        return path

    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self._dir.cleanup()

    def test_empty_when_unchanged(self) -> None:
        path = self._write({"use_peft": True, "lora_r": 16, "learning_rate": 1e-4})
        self.assertEqual(patch_recipe(path, lora_r=16, learning_rate=1e-4), "")

    def test_lora_patch_slug(self) -> None:
        path = self._write({"use_peft": True, "lora_r": 16, "lora_alpha": 32, "learning_rate": 2e-4})
        slug = patch_recipe(path, learning_rate=1e-4, lora_r=8)
        self.assertIn("lr", slug)
        self.assertIn("r8", slug)
        cfg = yaml.safe_load(path.read_text())
        self.assertEqual(cfg["lora_r"], 8)
        self.assertEqual(cfg["learning_rate"], 1e-4)
        self.assertTrue(path.read_text().startswith("#"))

    def test_auto_length_pins_and_reuses_profile(self):
        root = Path(self._dir.name)
        data = root / "train.jsonl"
        data.write_text(json.dumps({"messages": [{"role": "assistant", "content": "hello"}]}) + "\n")
        config = root / ("a" * 40) / "config.json"
        config.parent.mkdir()
        config.write_text(json.dumps({"text_config": {"max_position_embeddings": 8192}}))
        path = self._write({"model_name_or_path": "Qwen/Qwen4-35B-A3B", "dataset": [str(data)], "max_length": 2048})
        tokenizer = Mock(eos_token_id=1, return_value={"input_ids": [2] * 2048})
        with patch("posttrain.scripts.patch_recipe.__file__", str(root / "posttrain/scripts/patch_recipe.py")), patch(
            "huggingface_hub.hf_hub_download", return_value=str(config)
        ), patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer) as load:
            self.assertEqual(patch_recipe(path, max_length="auto"), "len4096")
            recipe = yaml.safe_load(path.read_text())
            self.assertEqual(recipe["max_length"], 4096)
            self.assertEqual(recipe["model_revision"], "a" * 40)
            patch_recipe(path, max_length="auto")
            load.assert_called_once()
            data.write_text(data.read_text().replace("hello", "longer"))
            tokenizer.return_value = {"input_ids": [2] * 8193}
            with self.assertRaisesRegex(ValueError, "exceeds model context"):
                patch_recipe(path, max_length="auto")
            self.assertEqual(yaml.safe_load(path.read_text()), recipe)

    def test_numeric_length_stays_explicit(self):
        path = self._write({"max_length": 2048})
        self.assertEqual(patch_recipe(path, max_length=8192), "len8192")
        self.assertEqual(yaml.safe_load(path.read_text()), {"max_length": 8192})

    def test_batch_knobs_patch_any_method(self) -> None:
        path = self._write({"use_peft": False, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 16})
        slug = patch_recipe(path, per_device_train_batch_size=4, gradient_accumulation_steps=2)
        self.assertEqual(slug, "bs4-ga2")
        cfg = yaml.safe_load(path.read_text())
        self.assertEqual((cfg["per_device_train_batch_size"], cfg["gradient_accumulation_steps"]), (4, 2))
        self.assertEqual(patch_recipe(path, per_device_train_batch_size=4), "")
        with self.assertRaises(ValueError):
            patch_recipe(path, gradient_accumulation_steps=0)

    def test_full_ft_refuses_lora(self) -> None:
        path = self._write({"use_peft": False, "learning_rate": 1e-5})
        with self.assertRaisesRegex(ValueError, "lora_r"):
            patch_recipe(path, lora_r=8)


if __name__ == "__main__":
    unittest.main()
