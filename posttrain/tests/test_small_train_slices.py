"""Offline runs reuse a saved slice when the exact sample size is not the one on disk."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "small_train"))

import data  # noqa: E402


def _source() -> data.Source:
    return data.Source(entry_id="sci_example", hf_path="org/example", format="messages")


class OfflineSliceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.env = {
            "HF_HOME": str(self.home),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
        self._old = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)
        root = self.home / "small_train_slices"
        root.mkdir()
        rows = [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": str(i)}]}
                for i in range(82)]
        (root / "sci_example__deadbeef0000.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))

    def tearDown(self):
        for key, value in self._old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tmp.cleanup()

    def test_offline_uses_a_slice_from_another_sample_size(self):
        train, held, stats = data.load_rows(_source(), 33, 8, seed=0)
        self.assertEqual(len(train) + len(held), 41)
        self.assertEqual(stats["origin"], "saved-slice")
        self.assertEqual(train[0]["source"], "sci_example")

    def test_offline_with_nothing_cached_names_the_switch(self):
        for path in (self.home / "small_train_slices").glob("*.jsonl"):
            path.unlink()
        with self.assertRaisesRegex(ValueError, "HF_HUB_OFFLINE=0"):
            data.load_rows(_source(), 33, 8, seed=0)


if __name__ == "__main__":
    unittest.main()
