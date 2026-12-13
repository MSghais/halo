"""Modal row caps preserve native splits and their schema in the launch snapshot."""

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from datasets import Dataset, DatasetDict, load_from_disk
from ruamel.yaml import YAML

from posttrain.limits import parse_row_limit


def load_launcher():
    modal = types.ModuleType("modal")
    application = Mock()
    application.function.side_effect = lambda **kwargs: lambda function: function
    application.local_entrypoint.side_effect = lambda **kwargs: lambda function: function
    modal.App = Mock(return_value=application)
    modal.Image = Mock()
    modal.Secret = Mock()
    modal.Volume = Mock()
    path = Path(__file__).resolve().parents[1] / "modal" / "halo_app.py"
    spec = importlib.util.spec_from_file_location("halo_launcher_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modal": modal}), patch.dict(os.environ, {"POSTTRAIN_TRACK": "mistral"}):
        spec.loader.exec_module(module)
    return module


class ModalRowLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = load_launcher()

    def test_fixed_split_and_final_evaluation(self):
        from posttrain import layout

        self.addCleanup(os.chdir, Path.cwd())
        loader = types.ModuleType("halo.data.sources.loading")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules, {"halo.data.sources.loading": loader}
        ), patch.object(self.launcher, "_halo_parser_dataclasses", return_value=(object,)), patch.object(
            self.launcher, "REPO_ROOT", Path(tmp)
        ):
            root = Path(tmp)
            data = "posttrain/datasets/out/cyber_mix_123"
            native = DatasetDict({"train": Dataset.from_dict({"id": [0, 1]}), "test": Dataset.from_dict({"id": [2]})})
            native.save_to_disk(str(root / data))
            (root / data / "unrelated.jsonl").touch()
            loader.load_datasets_auto = Mock(return_value=(native, False))
            snapshot = root / "config.yaml"
            snapshot.write_text(f"dataset: [{data}]\ntest_size: null\nmax_steps: 11\n")
            track = Mock()
            track.config_path.return_value = snapshot
            files = layout.training_files(track, "sft", root=root)
            self.assertEqual(len(files), 7)
            self.assertNotIn(root / data / "unrelated.jsonl", files)
            for steps, overrides, expected in ((0, "", 11), (100, "", 25), (100, "--max_steps=17", 17)):
                self.launcher._schedule_cyber_loss(snapshot, steps, overrides)
                recipe = YAML(typ="safe").load(snapshot)
                self.assertEqual(recipe["eval_steps"], expected)
                self.assertEqual(recipe["eval_strategy"], "steps")
                self.assertTrue(recipe["eval_on_start"])
            with self.assertRaises(ValueError):
                self.launcher._schedule_cyber_loss(snapshot, 100, "--test_size=0.1")
            meta = self.launcher._materialize_row_limits(snapshot, root, "sft", "1", "full")
            self.assertEqual(meta["selected"], {"train": 1, "test": 1})
            self.assertEqual(list(load_from_disk(meta["path"])["test"]["id"]), [2])
            self.assertIsNone(loader.load_datasets_auto.call_args.args[1])

    def test_limit_parser(self):
        for value, expected in (("full", 0), ("0", 0), (0, 0), ("27", 27), (42, 42)):
            with self.subTest(value=value):
                self.assertEqual(parse_row_limit(value), expected)
        for value in ("", "-1", -1, "1.5", True, "all"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_row_limit(value)

    def test_caps_preserve_disjoint_splits_and_disable_resplitting(self):
        self._check_caps("7", "full", 7, 5)
        self._check_caps("full", "2", 20, 2)
        self._check_caps("full", "full", 20, 5)
        self._check_caps("99", "99", 20, 5)

    def _check_caps(self, train_limit, heldout_limit, n_train, n_eval):
        native = DatasetDict({
            "train": Dataset.from_dict({"id": list(range(20)), "messages": [[{"role": "user", "content": "x"}]] * 20}),
            "test": Dataset.from_dict({"id": list(range(20, 25)), "messages": [[{"role": "user", "content": "x"}]] * 5}),
        })
        expected_train_ids = native["train"].shuffle(seed=9)["id"][:n_train] if n_train < 20 else list(range(20))
        expected_eval_ids = native["test"].shuffle(seed=9)["id"][:n_eval] if n_eval < 5 else list(range(20, 25))
        loader = types.ModuleType("halo.data.sources.loading")
        loader.load_datasets_auto = Mock(return_value=(native, False))
        args_class = type("Arguments", (), {"conversation_field": "prompt"})
        original_dir = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, {"halo.data.sources.loading": loader}), patch.object(
                self.launcher, "_halo_parser_dataclasses", return_value=(args_class,)
            ):
                root = Path(temporary)
                snapshot = root / "config.yaml"
                snapshot.write_text("dataset: org/source\ntest_size: 0.2\ndataset_ratio: 0.5\nconversation_field: messages\nseed: 9\n")
                meta = self.launcher._materialize_row_limits(snapshot, root, "sft", train_limit, heldout_limit)
                config = YAML(typ="safe").load(snapshot)
                result = load_from_disk(config["dataset"])
                self.assertEqual(len(result["train"]), n_train)
                self.assertEqual(len(result["test"]), n_eval)
                self.assertEqual(list(result["train"]["id"]), expected_train_ids)
                self.assertEqual(list(result["test"]["id"]), expected_eval_ids)
                self.assertFalse(set(result["train"]["id"]) & set(result["test"]["id"]))
                self.assertEqual(result["train"].features, native["train"].features)
                self.assertIsNone(config["test_size"])
                self.assertIsNone(config["dataset_ratio"])
                self.assertEqual(meta["available"], {"train": 20, "test": 5})
                self.assertEqual(meta["selected"], {"train": n_train, "test": n_eval})
                args, kwargs = loader.load_datasets_auto.call_args
                self.assertEqual(args, ("org/source", 0.2, 0.5))
                self.assertEqual(kwargs["conversation_field"], "messages")
                self.assertNotIn("seed", kwargs)
        finally:
            os.chdir(original_dir)

    def test_cpu_warmup_and_training_share_only_matching_local_splits(self):
        loader = types.ModuleType("halo.data.sources.loading")
        native = DatasetDict({
            "train": Dataset.from_dict({"id": list(range(20))}),
            "test": Dataset.from_dict({"id": [20, 21]}),
        })
        loader.load_datasets_auto = Mock(side_effect=lambda *args, **kwargs: (DatasetDict(native), False))
        self.addCleanup(os.chdir, Path.cwd())
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules, {"halo.data.sources.loading": loader}
        ), patch.object(self.launcher, "_halo_parser_dataclasses", return_value=(object,)), patch.object(
            self.launcher, "RUNS_PATH", tmp
        ):
            root = Path(tmp)
            data = root / "data.jsonl"
            data.write_text("{}")
            snapshot = root / "config.yaml"
            config = f"dataset: [{data}]\ntest_size: 0.1\nseed: 9\n"
            snapshot.write_text(config)
            prepare = self.launcher._materialize_row_limits
            warm = prepare(snapshot, None, "sft", "5", "1")
            self.assertEqual(warm["cache"], "miss")
            self.assertEqual(snapshot.read_text(), config)
            snapshot.write_text(config + "learning_rate: 0.0001\n")
            hit = prepare(snapshot, root, "sft", "5", "1")
            self.assertEqual(hit["cache"], "hit")
            self.assertEqual(hit["path"], warm["path"])
            self.assertEqual(YAML(typ="safe").load(snapshot)["dataset"], hit["path"])
            expected = list(native["train"].shuffle(seed=9)["id"][:5])
            self.assertEqual(list(load_from_disk(hit["path"])["train"]["id"]), expected)
            loader.load_datasets_auto.assert_called_once()
            snapshot.write_text(config.replace("seed: 9", "seed: 8"))
            self.assertEqual(prepare(snapshot, None, "sft", "5", "1")["cache"], "miss")
            snapshot.write_text(config)
            self.assertEqual(prepare(snapshot, None, "sft", "6", "1")["cache"], "miss")
            data.write_text("{}\n{}")
            self.assertEqual(prepare(snapshot, None, "sft", "5", "1")["cache"], "miss")

    def test_token_cache_tracks_pinned_tokenizer_and_split_but_not_lr(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "recipe.yaml"
            selection = {"cache": "hit", "path": "/runs/split/a"}
            cache = self.launcher._tokenization_cache
            config = "model_name_or_path: org/model\nmodel_revision: " + "a" * 40 + "\n"
            snapshot.write_text(config)
            first = cache(snapshot, selection)
            self.assertTrue(first.startswith("/root/.cache/huggingface/datasets/halo-maps/"))
            snapshot.write_text(config + "learning_rate: 0.1\n")
            self.assertEqual(cache(snapshot, selection), first)
            self.assertNotEqual(cache(snapshot, dict(selection, path="b")), first)
            snapshot.write_text(config + "tokenizer_subfolder: compat\n")
            self.assertNotEqual(cache(snapshot, selection), first)
            snapshot.write_text(config.replace("a" * 40, "main"))
            self.assertIsNone(cache(snapshot, selection))

    def test_mount_selects_only_declared_data_across_stages(self):
        from posttrain import layout

        with tempfile.TemporaryDirectory() as tmp, patch.object(layout, "REPO_ROOT", Path(tmp)), patch.object(
            layout, "DATASETS_DIR", Path(tmp) / "posttrain/datasets"
        ):
            out = layout.DATASETS_DIR / "out"
            out.mkdir(parents=True)
            track = Mock()
            track.config_path.side_effect = lambda name: Path(tmp) / name
            for name in ("sft", "dpo", "unrelated"):
                (out / f"{name}.jsonl").touch()
                (Path(tmp) / name).write_text(f"dataset: [posttrain/datasets/out/{name}.jsonl]")
            files = layout.training_files(track, "sft:dpo:")
            self.assertEqual(files, [out / "dpo.jsonl", out / "sft.jsonl"])
            (Path(tmp) / "sft").write_text("dataset: posttrain/datasets/out/../private.jsonl")
            with self.assertRaises(ValueError):
                layout.training_files(track, "sft")

    def test_omitted_limits_do_not_load_or_rewrite_data(self):
        self.assertIsNone(self.launcher._materialize_row_limits(Path("missing"), Path("missing"), "sft", "", ""))

    def test_refuses_missing_disjoint_split_before_loading(self):
        loader = types.ModuleType("halo.data.sources.loading")
        loader.load_datasets_auto = Mock()
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, {"halo.data.sources.loading": loader}), patch.object(
            self.launcher, "_halo_parser_dataclasses", return_value=(type("Arguments", (), {}),)
        ):
            root = Path(temporary)
            snapshot = root / "config.yaml"
            snapshot.write_text("dataset: org/source\n")
            with self.assertRaisesRegex(ValueError, "disjoint held-out split"):
                self.launcher._materialize_row_limits(snapshot, root, "sft", "5", "full")
            loader.load_datasets_auto.assert_not_called()


if __name__ == "__main__":
    unittest.main()
