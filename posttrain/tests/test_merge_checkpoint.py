"""Checkpoint handoff helpers for two-stage experiments."""

import tempfile
import unittest
from pathlib import Path

from posttrain.merge_checkpoint import find_model_dir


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


if __name__ == "__main__":
    unittest.main()
