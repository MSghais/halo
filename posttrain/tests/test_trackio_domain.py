"""Trackio Group-by domain: stamp config and publish Halo runs into the shared DB."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class PublishTrackioRunTests(unittest.TestCase):
    def test_stamps_domain_and_copies_into_shared_db(self):
        import trackio
        from trackio.sqlite_storage import SQLiteStorage

        from posttrain.launch import _trackio_dir, publish_trackio_run

        run_dir = Path(tempfile.mkdtemp()) / "run-trackio"
        shared = Path(tempfile.mkdtemp()) / "shared-trackio"
        with _trackio_dir(run_dir):
            trackio.init(
                project="ft-mistral",
                name="math-arm@stamp",
                config={"lr": 1e-4},
                space_id=None,
                embed=False,
                auto_log_gpu=False,
                auto_log_cpu=False,
            )
            trackio.log({"loss": 1.0}, step=0)
            trackio.finish()

        merged = publish_trackio_run(
            run_dir,
            project="ft-mistral",
            run_name="math-arm@stamp",
            config_updates={
                "domain": "math",
                "student": "ministral3-8b-instruct",
                "mode": "sft",
                "arm": "train",
            },
            shared_trackio_dir=shared,
        )
        self.assertEqual(merged["domain"], "math")
        self.assertEqual(merged["arm"], "train")
        with _trackio_dir(run_dir):
            self.assertEqual(SQLiteStorage.get_run_config("ft-mistral", "math-arm@stamp")["domain"], "math")
        with _trackio_dir(shared):
            shared_cfg = SQLiteStorage.get_run_config("ft-mistral", "math-arm@stamp")
            self.assertEqual(shared_cfg["domain"], "math")
            self.assertEqual(shared_cfg["student"], "ministral3-8b-instruct")
            self.assertGreaterEqual(len(SQLiteStorage.get_logs("ft-mistral", "math-arm@stamp")), 1)

    def test_missing_run_dir_returns_none(self):
        from posttrain.launch import publish_trackio_run

        self.assertIsNone(
            publish_trackio_run(
                Path(tempfile.mkdtemp()) / "missing",
                project="ft-mistral",
                run_name="nope",
                config_updates={"domain": "math"},
                shared_trackio_dir=Path(tempfile.mkdtemp()),
            )
        )

    def test_halo_trackio_name_stable_vs_unique(self):
        from posttrain.launch import filesystem_run_id, trackio_run_name

        arm = "sft_math_ministral3_8b_instruct"
        self.assertEqual(trackio_run_name(arm, mode="stable"), arm)
        rid = filesystem_run_id(arm)
        self.assertTrue(rid.startswith(f"{arm}@"), rid)
        self.assertEqual(trackio_run_name(arm, mode="unique", run_id=rid), rid)

    def test_replace_trackio_runs_removes_train_and_score_arms(self):
        import trackio
        from trackio.sqlite_storage import SQLiteStorage

        from posttrain.launch import _trackio_dir, replace_trackio_runs

        db = Path(tempfile.mkdtemp()) / "trackio"
        names = ["minicpm5-1b_math_qlora", "minicpm5-1b_math_qlora_base", "minicpm5-1b_math_qlora_tuned"]
        with _trackio_dir(db):
            for name in names:
                trackio.init(
                    project="halo-small-train",
                    name=name,
                    config={"arm": name.rsplit("_", 1)[-1]},
                    space_id=None,
                    embed=False,
                    auto_log_gpu=False,
                    auto_log_cpu=False,
                )
                trackio.log({"loss": 1.0}, step=0)
                trackio.finish()
            replace_trackio_runs("halo-small-train", names)
            for name in names:
                self.assertIsNone(SQLiteStorage.get_run_config("halo-small-train", name), name)
                self.assertEqual(SQLiteStorage.get_logs("halo-small-train", name), [])

    def test_write_trackio_config_enables_efficiency_metrics(self):
        from ruamel.yaml import YAML

        from posttrain.launch import write_trackio_config

        src = Path(tempfile.mkdtemp()) / "base.yaml"
        dest = Path(tempfile.mkdtemp()) / "config.trackio.yaml"
        src.write_text(
            "model_name_or_path: openai/gpt-oss-20b\nreport_to: none\nlearning_rate: 1.0e-4\n",
            encoding="utf-8",
        )
        write_trackio_config(src, dest, project="ft-mistral", run_name="arm@stamp")
        data = YAML(typ="safe").load(dest)
        self.assertEqual(data["report_to"], "trackio")
        self.assertEqual(data["project"], "ft-mistral")
        self.assertEqual(data["run_name"], "arm@stamp")
        self.assertIs(data["trackio_static_space_id"], False)
        self.assertIs(data["enable_efficiency_metrics"], True)


if __name__ == "__main__":
    unittest.main()
