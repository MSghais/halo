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
            "smoke": ["10", "16", "full", "tracks/mistral/evals/insurance-smoke.yaml"],
            "pilot": ["20", "full", "full", "tracks/mistral/evals/insurance-compare.yaml"],
            "full": ["0", "100", "32", "tracks/mistral/evals/insurance-compare.yaml"],
        }
        for name, budget in expected.items():
            with self.subTest(preset=name):
                values = experiment_preset.resolve_preset("mistral", "insurance", name)
                self.assertEqual(values, budget)
                spec = yaml.safe_load((ROOT / "posttrain" / values[3]).read_text())
                self.assertEqual(spec["domain"], "insurance")
                self.assertEqual(spec["tasks"], ["insurance_fr"])

    def test_pilot_uses_compare_suite_by_domain(self):
        from posttrain.experiments import load_eval_spec

        per_model = {
            ("mistral", "insurance"): ("tracks/mistral/evals/insurance-compare.yaml", 50),
            ("mistral", "banking"): ("tracks/mistral/evals/banking-compare.yaml", 50),
            ("mistral", "admin"): ("tracks/mistral/evals/admin-compare.yaml", 50),
            ("mistral", "fr_regulated"): ("tracks/mistral/evals/fr_regulated-compare.yaml", 50),
            ("nemotron", "accounting"): ("tracks/nemotron/evals/accounting-compare.yaml", 200),
            ("nemotron", "admin"): ("tracks/nemotron/evals/admin-compare.yaml", 50),
            ("nemotron", "finance"): ("tracks/nemotron/evals/finance-compare.yaml", 200),
            ("nemotron", "back_office"): ("tracks/nemotron/evals/back_office-compare.yaml", 200),
            ("qwen", "cyber"): ("tracks/qwen/evals/cyber-heldout.yaml", 0),
            ("inkling", "cyber"): ("tracks/inkling/evals/cyber-heldout.yaml", 0),
            ("gemma", "cyber"): ("tracks/qwen/evals/cyber-compare.yaml", 200),
        }
        for (track, domain), (rel, summary) in per_model.items():
            with self.subTest(track=track, domain=domain):
                preset = experiment_preset.load_preset(track, domain, "pilot")
                self.assertEqual(preset["eval_spec"], rel)
                self.assertNotIn("eval_limit", preset)
                spec = load_eval_spec(ROOT / "posttrain" / preset["eval_spec"])
                self.assertEqual(spec["limit"], summary)
                self.assertEqual(set(spec["limits"]), set(spec["tasks"]))
                if track == "inkling":
                    self.assertNotIn("tracks/qwen/", rel)
                    self.assertIn("cyber_eval", spec["tasks"])
    def test_business_full_budgets_cap_training_and_all_eval_tasks(self):
        from posttrain.experiments import load_eval_spec

        budgets = {
            ("mistral", "admin"): (100, 32),
            ("mistral", "banking"): (100, 32),
            ("mistral", "fr_regulated"): (100, 32),
            ("mistral", "insurance"): (100, 32),
            ("nemotron", "accounting"): (4000, 64),
            ("nemotron", "admin"): (1520, 32),
            ("nemotron", "back_office"): (4000, 64),
            ("nemotron", "finance"): (1920, 32),
        }
        for (track, domain), (train, heldout) in budgets.items():
            with self.subTest(track=track, domain=domain):
                full = experiment_preset.load_preset(track, domain, "full")
                self.assertEqual(full["steps"], 0)
                self.assertEqual(full["train_limit"], train)
                self.assertEqual(full["heldout_limit"], heldout)
                spec = load_eval_spec(ROOT / "posttrain" / full["eval_spec"])
                self.assertTrue(all(0 < cap <= 200 for cap in spec["limits"].values()))

    def test_nemotron_full_eval_specs(self):
        from posttrain.experiments import load_eval_spec

        cases = {
            "finance": (["finance_filings"], None, True),
            "accounting": (["mmlu_professional_accounting"], None, False),
            "admin": (
                ["admin_fr", "french_bench_boolqa", "french_bench_grammar", "french_bench_vocab",
                 "french_bench_reading_comp", "french_bench_arc_challenge", "french_bench_hellaswag"],
                ["admin_fr"],
                True,
            ),
            "back_office": (
                ["finance_filings", "admin_fr", "french_bench_boolqa", "french_bench_grammar",
                 "french_bench_vocab", "french_bench_reading_comp", "french_bench_arc_challenge",
                 "french_bench_hellaswag"],
                ["finance_filings", "admin_fr"],
                True,
            ),
        }
        for domain, (tasks, chat_tasks, chat_flag) in cases.items():
            with self.subTest(domain=domain):
                spec = load_eval_spec(ROOT / f"posttrain/tracks/nemotron/evals/{domain}.yaml")
                self.assertEqual(spec["tasks"], tasks)
                self.assertEqual(spec["seeds"], [1234])
                self.assertEqual(spec["limit"], 0)
                self.assertEqual(spec["apply_chat_template"], chat_flag)
                if chat_tasks is None:
                    self.assertNotIn("chat_tasks", spec)
                    self.assertTrue(all(v == chat_flag for v in spec["task_chat"].values()))
                else:
                    self.assertEqual(spec["chat_tasks"], chat_tasks)
                    for task in tasks:
                        self.assertEqual(spec["task_chat"][task], task in chat_tasks)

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
                eval_src = ROOT / "posttrain" / original["eval_spec"]
                eval_dst = base / original["eval_spec"]
                eval_dst.parent.mkdir(parents=True)
                eval_dst.write_text(eval_src.read_text())
                path.write_text(yaml.safe_dump(config))
                with patch.object(experiment_preset, "POSTTRAIN_DIR", base), self.assertRaisesRegex(
                    ValueError, "train_limit"
                ):
                    experiment_preset.resolve_preset("mistral", "insurance", "smoke")

    def test_sft_dpo_stack_shape(self):
        loaded = experiment_preset.load_preset("mistral", "insurance", "sft-dpo")
        self.assertEqual(loaded["kind"], "stack")
        self.assertEqual(loaded["adapter"], "lora")
        self.assertEqual(loaded["train_limit"], "full")
        self.assertEqual(loaded["eval_spec"], "tracks/mistral/evals/insurance-compare.yaml")
        self.assertEqual(
            [stage["method"] for stage in loaded["stages"]],
            ["sft", "dpo"],
        )
        self.assertEqual(
            [stage["data"] for stage in loaded["stages"]],
            ["catalog", "synth"],
        )
        with self.assertRaises(ValueError):
            experiment_preset.resolve_preset("mistral", "insurance", "sft-dpo")

    def test_stack_rejects_online_or_wrong_order(self):
        original = yaml.safe_load(
            (ROOT / "posttrain/tracks/mistral/presets/insurance.yaml").read_text()
        )
        bad_stacks = [
            {
                "adapter": "lora",
                "train_limit": "full",
                "heldout_limit": "full",
                "stages": [
                    {"method": "dpo", "data": "synth", "steps": 0},
                    {"method": "sft", "data": "catalog", "steps": 0},
                ],
            },
            {
                "adapter": "lora",
                "train_limit": "full",
                "heldout_limit": "full",
                "stages": [
                    {"method": "sft", "data": "catalog", "steps": 0},
                    {"method": "sft", "data": "catalog", "steps": 0},
                    {"method": "dpo", "data": "synth", "steps": 0},
                ],
            },
        ]
        for stack in bad_stacks:
            with self.subTest(stack=stack), tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                path = base / "tracks/mistral/presets/insurance.yaml"
                path.parent.mkdir(parents=True)
                config = dict(original)
                config["presets"] = {"bad": stack}
                # Copy eval spec target into the temp tree so load_preset can resolve it.
                eval_src = ROOT / "posttrain" / original["eval_spec"]
                eval_dst = base / original["eval_spec"]
                eval_dst.parent.mkdir(parents=True)
                eval_dst.write_text(eval_src.read_text())
                path.write_text(yaml.safe_dump(config))
                with patch.object(experiment_preset, "POSTTRAIN_DIR", base), self.assertRaises(ValueError):
                    experiment_preset.load_preset("mistral", "insurance", "bad")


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

    def test_inkling_cyber_pilot(self):
        from posttrain.experiments import load_eval_spec
        from posttrain.layout import load_track

        track = load_track("inkling", student="inkling2-mini")
        self.assertEqual((track.track_id, track.gpu), ("ft-inkling", "H200"))
        spec = load_eval_spec(ROOT / "posttrain/tracks/inkling/evals/cyber-heldout.yaml")
        self.assertIn("cyber_eval", spec["tasks"])
        self.assertEqual(spec["seeds"], [1234])
        self.assertEqual(spec["limit"], 0)
        self.assertNotIn("tracks/qwen/", str(ROOT / "posttrain" / "tracks/inkling/evals/cyber-heldout.yaml"))
        result = self.run_helper(
            "experiment", "--track", "inkling", "--student", "inkling2-mini", "--domain", "cyber",
            "--adapter", "lora", "--preset", "pilot", "--no-hf-push", "--dry-run",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        launch = result.stdout.splitlines()[-1]
        self.assertIn("tracks/inkling/evals/cyber-heldout.yaml", launch)
        self.assertNotIn("tracks/qwen/", launch)
        self.assertIn("--max-steps 100", launch)
        self.assertIn("--train-limit 128 --heldout-limit 16", launch)
        self.assertNotIn("--eval-limit", launch)

    def test_inkling_cyber_grpo_stack_dry_run(self):
        result = self.run_helper(
            "experiment", "--track", "inkling", "--student", "inkling2-mini", "--domain", "cyber",
            "--preset", "sft-grpo", "--dry-run",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        launch = next(line for line in result.stdout.splitlines() if "experiment_app.py::run" in line)
        self.assertIn("--stages", launch)
        self.assertIn("sft", launch)
        self.assertIn("grpo/offline", launch)
        self.assertIn("inkling2-mini__cyber__grpo-offline__lora.yaml", result.stdout)
        self.assertIn("tracks/inkling/evals/cyber-heldout.yaml", launch)
        self.assertNotIn("tracks/qwen/", launch)
        self.assertIn("--data synth", result.stdout)

    def test_qwen_cyber_presets(self):
        opts = ["--track", "qwen", "--student", "qwen4-35b-a3b", "--domain", "cyber", "--dry-run"]
        for name, steps, train, heldout, suite in [
            ("smoke", 10, 32, 8, "tracks/qwen/evals/cyber.yaml"),
            ("pilot", 100, 128, 16, "tracks/qwen/evals/cyber-heldout.yaml"),
            ("full", 0, "full", "full", "tracks/qwen/evals/cyber-heldout.yaml"),
        ]:
            result = self.run_helper("experiment", *opts, "--preset", name)
            self.assertEqual(result.returncode, 0, result.stderr)
            launch = result.stdout.splitlines()[-1]
            self.assertIn(suite, launch)
            self.assertIn(f"--budget-preset {name}", launch)
            self.assertIn(f"--max-steps {steps}", launch)
            self.assertIn(f"--train-limit {train} --heldout-limit {heldout}", launch)
            self.assertNotIn("--eval-limit", launch)

    def test_qwen_cyber_stacks_dry_run(self):
        opts = ["--track", "qwen", "--student", "qwen4-35b-a3b", "--domain", "cyber", "--dry-run"]
        for preset, second in (("sft-kto", "kto"), ("sft-grpo", "grpo/offline")):
            result = self.run_helper("experiment", *opts, "--preset", preset)
            self.assertEqual(result.returncode, 0, result.stderr)
            launch = next(line for line in result.stdout.splitlines() if "experiment_app.py::run" in line)
            self.assertIn("--stages", launch)
            self.assertIn("sft", launch)
            self.assertIn(second, launch)
            self.assertIn("qwen4-35b-a3b", result.stdout)
            self.assertIn("tracks/qwen/evals/cyber-heldout.yaml", launch)
            self.assertIn("--data synth", result.stdout)

    def test_split_only_preserves_overrides(self):
        opts = ["--track", "qwen", "--student", "qwen4-35b-a3b", "--domain", "cyber", "--dry-run"]
        result = self.run_helper("train", *opts, "--steps", "3", "--train-limit", "12", "--split-preset", "pilot")
        self.assertEqual(result.returncode, 0, result.stderr)
        launch = next(line for line in result.stdout.splitlines() if "modal/halo_app.py::launch" in line)
        self.assertIn("--max-steps 3", launch)
        self.assertIn("--train-limit 12 --heldout-limit 16", launch)
        self.assertNotIn("--eval-limit", result.stdout)
        result = self.run_helper("experiment", *opts, "--preset", "smoke", "--split-preset", "pilot")
        self.assertEqual(result.returncode, 0, result.stderr)
        launch = next(line for line in result.stdout.splitlines() if "modal/experiment_app.py::run" in line)
        self.assertIn("--max-steps 10 --stage all", launch)
        self.assertIn("--train-limit 128 --heldout-limit 16", launch)
        self.assertIn("tracks/qwen/evals/cyber.yaml", result.stdout)
        self.assertNotIn("--eval-limit", result.stdout)

    def test_smoke_routes_experiment_with_private_push_default(self):
        result = self.run_helper("experiment", "--domain", "insurance", "--preset", "smoke")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.log.read_text()
        self.assertIn("<--eval-spec> <tracks/mistral/evals/insurance-smoke.yaml>", calls)
        self.assertIn("<--max-steps> <10> <--stage> <all>", calls)
        self.assertIn("<--train-limit> <16> <--heldout-limit> <full>", calls)
        self.assertNotIn("--eval-limit", calls)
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
        self.assertIn("insurance-compare.yaml", calls)
        self.assertNotIn("--eval-limit", calls)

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
            ("experiment", "--domain", "insurance", "--preset", "sft-dpo", "--steps", "5"),
            ("experiment", "--domain", "insurance", "--preset", "sft-dpo", "--method", "dpo"),
        ):
            with self.subTest(args=args):
                result = self.run_helper(*args, "--dry-run")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.log.exists(), "invalid selection composed or launched a job")

    def test_stack_dry_run_passes_stages_json(self):
        result = self.run_helper("experiment", "--domain", "insurance", "--preset", "sft-dpo", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        launch = next(line for line in result.stdout.splitlines() if "modal/experiment_app.py::run" in line)
        self.assertIn("--stages", launch)
        self.assertIn("sft", launch)
        self.assertIn("dpo", launch)
        self.assertIn("__sft__lora.yaml", launch)
        self.assertIn("__dpo__lora.yaml", launch)
        self.assertIn("insurance-compare.yaml", launch)
        self.assertNotIn("--max-steps", launch)
        self.assertNotIn("--config ", launch)
        self.assertNotIn("--eval-limit", launch)
        calls = self.log.read_text() if self.log.exists() else ""
        self.assertNotIn("<modal>", calls)

    def test_adapter_flag_lands_in_composed_stem(self):
        result = self.run_helper(
            "compose", "--domain", "insurance", "--adapter", "full", "--dry-run",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        compose = next(line for line in result.stdout.splitlines() if "compose_config.py" in line)
        self.assertIn("--adapter full", compose)


if __name__ == "__main__":
    unittest.main()
