"""Offline runs reuse a saved slice when the exact sample size is not the one on disk."""

import json
import os
import sys
import tempfile
import unittest
import unittest.mock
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

    def test_offline_miss_downloads_instead_of_raising(self):
        for path in (self.home / "small_train_slices").glob("*.jsonl"):
            path.unlink()
        row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}

        class _Stream:
            def __iter__(self):
                return iter([row, row])

            def shuffle(self, **_kwargs):
                return self

        seen = {}

        def _fake_load(**kwargs):
            seen["offline_env"] = os.environ.get("HF_HUB_OFFLINE")
            seen["path"] = kwargs["path"]
            return _Stream()

        import datasets
        with unittest.mock.patch.object(datasets, "load_dataset", _fake_load):
            train, held, stats = data.load_rows(_source(), 1, 1, seed=0)
        self.assertEqual(seen["offline_env"], "0")
        self.assertEqual(seen["path"], "org/example")
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(len(train) + len(held), 2)
        self.assertEqual(stats["origin"], "hub-stream")

    def test_dataset_label_names_the_hub_set_and_cache_bytes(self):
        self.assertEqual(
            data.describe_dataset({"hf_dataset": "org/name", "config": "sub", "split": "test"}),
            "org/name [sub] split=test",
        )
        self.assertEqual(data.describe_dataset({}), "")
        self.assertEqual(data.dataset_cache_bytes(""), 0)
        blobs = self.home / "hub" / "datasets--org--name" / "blobs"
        blobs.mkdir(parents=True)
        (blobs / "aa").write_bytes(b"x" * 100)
        self.assertEqual(data.dataset_cache_bytes("org/name"), 100)
        self.assertEqual(data.format_mb(100), "0.0 MB")

    def test_allow_hub_download_restores_the_offline_flag(self):
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        with data.allow_hub_download():
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "0")
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")


if __name__ == "__main__":
    unittest.main()
