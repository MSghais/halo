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


if __name__ == "__main__":
    unittest.main()
