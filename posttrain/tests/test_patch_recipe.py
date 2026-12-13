"""patch_recipe applies Halo knobs and returns a launch variant slug."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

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

    def test_full_ft_refuses_lora(self) -> None:
        path = self._write({"use_peft": False, "learning_rate": 1e-5})
        with self.assertRaisesRegex(ValueError, "lora_r"):
            patch_recipe(path, lora_r=8)


if __name__ == "__main__":
    unittest.main()
