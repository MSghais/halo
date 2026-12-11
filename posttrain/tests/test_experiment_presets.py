"""Insurance presets route bounded experiments without calling Modal."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from posttrain.scripts import experiment_preset

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "posttrain" / "modal-commands.sh"


class PresetConfigTests(unittest.TestCase):
    def test_seed_pack_budgets_and_eval_spec(self):
        expected = {
            "smoke": ["10", "16", "full", "5"],
            "pilot": ["20", "full", "full", "full"],
            "full": ["0", "full", "full", "full"],
        }
        for name, budget in expected.items():
            with self.subTest(preset=name):
                values = experiment_preset.resolve_preset("mistral", "insurance", name)
                self.assertEqual(values[:4], budget)
                spec = yaml.safe_load((ROOT / "posttrain" / values[4]).read_text())
                self.assertEqual(spec["domain"], "insurance")
                self.assertEqual(spec["tasks"], ["insurance_fr"])

    def test_rejects_bad_names_and_missing_presets(self):
        for track, domain, name in (
            ("mistral", "insurance", "typo"),
            ("mistral", "math", "smoke"),
            ("../mistral", "insurance", "smoke"),
        ):
            with self.subTest(track=track, domain=domain, name=name), self.assertRaises(ValueError):
                experiment_preset.resolve_preset(track, domain, name)

    def test_invalid_budget_values_fail_before_command_construction(self):
        original = yaml.safe_load(
            (ROOT / "posttrain/tracks/mistral/presets/insurance.yaml").read_text()
        )
        for value in (True, -1, 1.5, "100", "all"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                path = base / "tracks/mistral/presets/insurance.yaml"
                path.parent.mkdir(parents=True)
                config = dict(original)
                config["presets"] = {"smoke": dict(original["presets"]["smoke"], train_limit=value)}
                path.write_text(yaml.safe_dump(config))
                with patch.object(experiment_preset, "POSTTRAIN_DIR", base), self.assertRaisesRegex(
                    ValueError, "train_limit"
                ):
                    experiment_preset.resolve_preset("mistral", "insurance", "smoke")


class PresetCommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.log = self.base / "calls"
        stub = self.base / "uv"
        stub.write_text(
            '#!/usr/bin/env bash\n'
            'if [[ "$*" == *scripts/experiment_preset.py* ]]; then\n'
            '  shift 2\n'
            '  exec "$PRESET_TEST_PYTHON" "$@"\n'
            'fi\n'
            'printf "push=%s" "$HALO_HF_PUSH" >> "$PRESET_TEST_LOG"\n'
            'printf " <%s>" "$@" >> "$PRESET_TEST_LOG"\n'
            'printf "\\n" >> "$PRESET_TEST_LOG"\n'
        )
        stub.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{self.base}:{os.environ['PATH']}",
                        PRESET_TEST_PYTHON=sys.executable, PRESET_TEST_LOG=str(self.log))
        self.env.pop("STUDENT", None)
        self.env.pop("POSTTRAIN_TRACK", None)

    def run_helper(self, *args):
        return subprocess.run(
            ["bash", str(HELPER), *args], cwd=self.base, env=self.env,
            capture_output=True, text=True, check=False,
        )

    def test_smoke_routes_experiment_with_private_push_default(self):
        result = self.run_helper("experiment", "--domain", "insurance", "--preset", "smoke")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.log.read_text()
        self.assertIn("<--eval-spec> <tracks/mistral/evals/insurance.yaml>", calls)
        self.assertIn("<--max-steps> <10> <--stage> <all>", calls)
        self.assertIn("<--train-limit> <16> <--heldout-limit> <full> <--eval-limit> <5>", calls)
        self.assertIn("push=1", calls)
        self.assertIn("<modal/experiment_app.py::run>", calls)

    def test_cli_overrides_win_in_either_argument_order(self):
        overrides = ["--steps", "3", "--n-train", "7", "--n-eval", "1", "--eval-limit", "2"]
        for options in (["--preset", "full", *overrides], [*overrides, "--preset", "full"]):
            result = self.run_helper("experiment", "--domain", "insurance", *options, "--dry-run")
            self.assertEqual(result.returncode, 0, result.stderr)
            launch = next(line for line in result.stdout.splitlines() if "modal/experiment_app.py::run" in line)
            self.assertIn("--max-steps 3", launch)
            self.assertIn("--train-limit 7 --heldout-limit 1 --eval-limit 2", launch)
            self.assertEqual(launch.count("--train-limit"), 1)
            calls = self.log.read_text() if self.log.exists() else ""
            self.assertNotIn("compose_config.py", calls)
            self.assertNotIn("<modal>", calls)

    def test_baseline_and_upload_opt_out(self):
        result = self.run_helper("baseline", "--domain", "insurance", "--preset", "full", "--no-hf-push")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.log.read_text()
        self.assertIn("push=0", calls)
        self.assertIn("<--max-steps> <0> <--stage> <baseline>", calls)

    def test_explicit_eval_spec_overrides_preset(self):
        spec = self.base / "insurance development.yaml"
        spec.write_text("domain: insurance\ntasks: [insurance_fr]\nseeds: [7]\n")
        result = self.run_helper(
            "experiment", "--domain", "insurance", "--preset", "smoke", "--eval-spec", str(spec),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"<--eval-spec> <{spec}>", self.log.read_text())

    def test_invalid_selections_fail_before_compose_or_modal(self):
        for args in (
            ("experiment", "--domain", "insurance", "--preset", "typo"),
            ("experiment", "--domain", "math", "--preset", "smoke"),
            ("train", "--domain", "insurance", "--preset", "smoke"),
            ("models", "--preset", "smoke"),
            ("experiment", "--domain", "insurance", "--preset", "smoke", "--data", "synth"),
            ("experiment", "--domain", "insurance", "--preset", "smoke", "--method", "dpo"),
        ):
            with self.subTest(args=args):
                result = self.run_helper(*args, "--dry-run")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.log.exists(), "invalid selection composed or launched a job")


if __name__ == "__main__":
    unittest.main()
