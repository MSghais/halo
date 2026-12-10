"""Full dataset requests consume complete sources and keep held-out rows disjoint."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import datasets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "small_train"))

import data  # noqa: E402
import local_run  # noqa: E402


def rows(count):
    return [{"messages": [{"role": "user", "content": str(i)},
                          {"role": "assistant", "content": "answer"}]} for i in range(count)]


class FullLimitTests(unittest.TestCase):
    def test_jsonl_full_modes_keep_disjoint_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows(20)))
            for train_limit, heldout_limit, expected in ((0, 3, (17, 3)), (4, 0, (4, 16)),
                                                        (0, 0, (16, 4)), (4, 3, (4, 3))):
                with self.subTest(train=train_limit, heldout=heldout_limit):
                    train, heldout, _ = data.load_jsonl_mix(path, train_limit, heldout_limit)
                    self.assertEqual((len(train), len(heldout)), expected)
                    train_ids = {row["messages"][0]["content"] for row in train}
                    heldout_ids = {row["messages"][0]["content"] for row in heldout}
                    self.assertFalse(train_ids & heldout_ids)

    def test_full_hub_load_bypasses_partial_caches_and_scan_cap(self):
        source = data.Source("example", "org/example", row_filter={"column": "keep", "equals": True})

        class Stream:
            def shuffle(self, **kwargs):
                return self

            def __iter__(self):
                yield from ({"keep": False} for _ in range(200_001))
                yield from ({**row, "keep": True} for row in rows(10))

        with patch.object(datasets, "load_dataset", return_value=Stream()) as load, \
             patch.object(data, "local_files", side_effect=AssertionError("partial cache used")), \
             patch.object(data, "_read_slice", side_effect=AssertionError("saved slice used")):
            train, heldout, stats = data.load_rows(source, 0, 2,
                                                  limits=data.DataLimits(stream_timeout=1e-12))
        self.assertEqual((len(train), len(heldout)), (8, 2))
        self.assertEqual(stats["read"], 200_011)
        self.assertFalse(stats["timed_out"])
        self.assertEqual(load.call_args.kwargs["path"], "org/example")

    def test_full_mix_does_not_skip_failed_sources(self):
        sources = [data.Source("one", "org/one"), data.Source("two", "org/two")]
        with patch.object(data, "load_rows", side_effect=OSError("incomplete source")), \
             self.assertRaisesRegex(RuntimeError, "full dataset load failed for one"):
            data.load_mix(sources, 0, 4)

    def test_full_mix_keeps_zero_sentinel_per_source(self):
        source = data.Source("one", "org/one")
        with patch.object(data, "load_rows", return_value=([{}], [{}], {})) as load:
            data.load_mix([source], 0, 0)
        self.assertEqual(load.call_args.args[1:], (0, 0))

    def test_negative_limits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            data.resolve_split_counts(20, -1, 0)

    def test_limit_smaller_than_source_count_preserves_full_opposite_split(self):
        sources = [data.Source(str(i), f"org/{i}") for i in range(3)]

        def loaded(source, n_train, n_eval, **kwargs):
            train = [{"source": source.entry_id, "id": f"{source.entry_id}-train"}]
            heldout = [{"source": source.entry_id, "id": f"{source.entry_id}-eval"}]
            return train, heldout, {"source": source.describe(), "train": 1, "eval": 1}

        for train_limit, heldout_limit, expected in ((1, 0, (1, 5)), (0, 1, (5, 1)), (1, 1, (1, 1))):
            with self.subTest(train=train_limit, heldout=heldout_limit), \
                 patch.object(data, "load_rows", side_effect=loaded):
                train, heldout, stats = data.load_mix(sources, train_limit, heldout_limit)
                self.assertEqual((len(train), len(heldout)), expected)
                self.assertEqual(sum(stat["train"] for stat in stats), len(train))
                self.assertEqual(sum(stat["eval"] for stat in stats), len(heldout))
                self.assertFalse({row["id"] for row in train} & {row["id"] for row in heldout})

    def test_cli_aliases_parse_full_without_loading_a_model(self):
        with patch.object(local_run, "cmd_train", return_value=0) as train:
            local_run.main(["train", "--domain", "math", "--train-limit", "full",
                            "--heldout-limit", "10", "--eval-limit", "full"])
        args = train.call_args.args[0]
        self.assertEqual((args.n_train, args.n_eval, args.eval_limit), (0, 10, 0))


if __name__ == "__main__":
    unittest.main()
