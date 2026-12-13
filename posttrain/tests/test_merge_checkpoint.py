"""Checkpoint handoff helpers for two-stage experiments."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrain.merge_checkpoint import find_model_dir, merge_or_copy_checkpoint


class FindModelDirTests(unittest.TestCase):
    def test_prefers_final_output_then_newest_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            older = output / "checkpoint-1"
            newer = output / "checkpoint-10"
            older.mkdir(parents=True)
            newer.mkdir()
            (older / "adapter_config.json").write_text("{}")
            (newer / "adapter_config.json").write_text("{}")
            self.assertEqual(find_model_dir(output), newer)
            (output / "adapter_config.json").write_text("{}")
            self.assertEqual(find_model_dir(output), output)

    def test_missing_markers_raise(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            output.mkdir()
            with self.assertRaises(FileNotFoundError):
                find_model_dir(output)


class MergeCheckpointTests(unittest.TestCase):
    def test_pinned_merge_uses_halo_and_reuses_only_the_matching_export(self):
        revision = "a" * 40
        with tempfile.TemporaryDirectory() as temporary, patch("posttrain.merge_checkpoint.subprocess.run") as run:
            root = Path(temporary)
            adapter = root / "output"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}")
            old_export = root / "merged" / "output"
            old_export.mkdir(parents=True)
            (old_export / "config.json").write_text("{}")

            def export(cmd, **kwargs):
                self.assertTrue(kwargs["check"])
                self.assertEqual(cmd[1:3], ["-m", "scripts.after_training.merge_peft_adapters"])
                self.assertEqual(cmd[cmd.index("--adapter_dir") + 1], str(adapter))
                self.assertEqual(cmd[cmd.index("--base_revision") + 1], revision)
                self.assertEqual(cmd[cmd.index("--dtype") + 1], "bfloat16")
                self.assertNotIn("--streaming", cmd)
                destination = Path(cmd[cmd.index("--output_dir") + 1])
                destination.mkdir()
                (destination / "config.json").write_text("{}")

            run.side_effect = export
            merged = merge_or_copy_checkpoint(root, base_revision=revision)
            self.assertNotEqual(merged, old_export)
            self.assertTrue((merged / "config.json").is_file())
            self.assertEqual(merge_or_copy_checkpoint(root, base_revision=revision), merged)
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
