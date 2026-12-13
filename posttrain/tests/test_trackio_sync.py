"""Replay, round-trip and failure behavior for the Halo dashboard."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from trackio.sqlite_storage import SQLiteStorage
from trackio.table import Table

from posttrain.launch import _trackio_dir, read_trackio_series
from posttrain.scripts.sync_trackio import merge_snapshot
from posttrain.scripts.trackio_graphs import render, snapshot
from posttrain.tracking import publish_comparison, volume_snapshot


class DashboardTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.cloud = self.root / "cloud"
        self.local = self.root / "local"
        self.project = "ft-mistral"
        self.metric = {
            "per_seed": [{"seed": 3, "baseline": 0.5, "trained": 0, "delta": -0.5}],
            "baseline_mean": 0.5,
            "trained_mean": 0,
            "delta_mean": -0.5,
        }
        self.state = {
            "request": {"trackio": True},
            "training_config": "use_peft: true",
            "results": {
                "train": {"run_id": "r", "method": "sft", "exit_code": 0, "trackio": {"project": self.project}}
            },
            "experiment_id": "e",
            "comparison": {
                "schema": "halo-comparison/v1",
                "run_id": "r",
                "experiment_id": "e",
                "seeds": [3],
                "limited": False,
                "settings": {},
                "tasks": {"insurance_fr": {"version": 2, "n": 2, "metrics": {"accuracy,none": self.metric}}},
            },
        }

    def test_round_trip_preserves_local_and_keeps_real_zero(self):
        with _trackio_dir(self.local):
            SQLiteStorage.bulk_log(self.project, "local", [{"loss": 1.5}], config={"source": "local"})
        for expected in [1, 0]:
            self.assertEqual(publish_comparison(self.cloud, self.project, self.state), expected)
            merge_snapshot(self.cloud / "ft-mistral.db", self.local / "ft-mistral.db")
        with closing(sqlite3.connect(self.local / "ft-mistral.db")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM metrics").fetchone()[0], 2)
            name, raw = db.execute("SELECT run_name,metrics FROM metrics WHERE run_name != 'local'").fetchone()
        table = json.loads(raw)["benchmark/summary"]
        self.assertEqual(table["_type"], Table.TYPE)
        self.assertEqual(table["_value"][0]["Tuned_sft_lora"], 0)
        self.assertEqual(table["_value"][0]["Delta"], -0.5)
        with _trackio_dir(self.local):
            self.assertEqual(SQLiteStorage.get_run_config(self.project, name)["status"], "preview")
            self.assertEqual(SQLiteStorage.get_logs(self.project, "local")[0]["loss"], 1.5)

    def test_graphs_join_by_training_id_and_preserve_both_losses(self):
        self.state["comparison"]["heldout_loss"] = {"base": 3, "trained": 2, "delta": -1}
        publish_comparison(self.cloud, self.project, self.state)
        with _trackio_dir(self.cloud):
            SQLiteStorage.bulk_log(
                self.project,
                "stable-name",
                [{"train/global_step": 0, "eval/loss": 3}, {"train/global_step": 10, "eval/loss": 1}],
                config={"training_run": "r"},
            )
            SQLiteStorage.bulk_log(
                self.project, "smoke", [{"train/global_step": 1, "train/loss": 0}], config={"training_run": "s"}
            )
        db = self.cloud / "ft-mistral.db"
        views = snapshot(db)
        self.assertEqual(len(views), 2)
        paired = next(view for view in views if "scores" in view)
        self.assertEqual(paired["curves"]["Loss"]["eval"], [[0, 3], [10, 1]])
        self.assertEqual(paired["reported"], 2)
        smoke = next(view for view in views if view["name"] == "smoke")
        self.assertEqual(smoke["curves"]["Loss"]["train"], [[1, 0]])
        self.assertNotIn("scores", smoke)
        self.assertNotIn("/*RUNS*/", render(db).read_text())

    def test_failed_snapshot_does_not_replace_project(self):
        publish_comparison(self.cloud, self.project, self.state)
        original = (self.cloud / "ft-mistral.db").read_bytes()
        volume = Mock()
        with (
            patch("posttrain.tracking.project_writer", return_value=nullcontext()),
            self.assertRaises(ValueError),
            volume_snapshot(volume, self.cloud, self.project) as scratch,
        ):
            self.metric["delta_mean"] = 1
            publish_comparison(scratch, self.project, self.state)
        volume.commit.assert_not_called()
        self.assertEqual((self.cloud / "ft-mistral.db").read_bytes(), original)

    def test_failed_or_disabled_training(self):
        self.state["results"]["train"]["exit_code"] = 1
        with self.assertRaises(ValueError):
            publish_comparison(self.cloud, self.project, self.state)
        self.state["request"]["trackio"] = False
        self.assertEqual(publish_comparison(self.cloud, self.project, self.state), 0)
        self.assertFalse(self.cloud.exists())

    def test_halo_and_local_loss_keys(self):
        with _trackio_dir(self.cloud):
            SQLiteStorage.bulk_log(
                self.project,
                "r",
                [
                    {"eval/loss": 3, "train/global_step": 0},
                    {"train/loss": 2, "train/global_step": 1},
                    {"eval/loss": 1, "train/global_step": 1},
                    {"loss": 0.5},
                ],
                steps=[0, 1, 2, 3],
            )
        series = read_trackio_series(self.cloud, project=self.project, run_name="r")
        self.assertEqual(series["eval_loss"][-1], {"step": 1, "value": 1})
        self.assertEqual([p["value"] for p in series["loss"]], [2, 0.5])
