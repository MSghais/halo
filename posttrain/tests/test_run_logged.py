"""CPU tests for streaming child output through ``run_logged``."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

from posttrain.launch import run_logged


class RunLoggedTests(unittest.TestCase):
    def test_echoes_progress_and_metrics_keeps_raw_cr_merges_stderr(self) -> None:
        times = iter([0.0, 0.5, 1.5])

        def clock() -> float:
            return next(times)

        child = (
            "import sys\n"
            "sys.stdout.write('prog 1\\r')\n"
            "sys.stdout.write('prog 2\\r')\n"
            "sys.stdout.write(\"{'loss': 0.1}\\n\")\n"
            "sys.stderr.write('warn\\n')\n"
            "sys.exit(7)\n"
        )
        echo = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "run.log"
            log_path.write_text("$ child\n\n", encoding="utf-8")
            code = run_logged(
                [sys.executable, "-c", child],
                log_path,
                echo=echo,
                clock=clock,
                progress_interval_sec=1.0,
            )
            raw = log_path.read_bytes()

        self.assertEqual(code, 7)
        echoed = echo.getvalue()
        self.assertIn("prog 1\n", echoed)
        self.assertNotIn("prog 2", echoed)  # throttled at t=0.5
        self.assertIn("{'loss': 0.1}\n", echoed)
        self.assertIn("warn\n", echoed)
        self.assertIn(b"prog 1\rprog 2\r", raw)
        self.assertIn(b"{'loss': 0.1}\n", raw)
        self.assertIn(b"warn\n", raw)
        self.assertTrue(raw.startswith(b"$ child\n\n"))


if __name__ == "__main__":
    unittest.main()
