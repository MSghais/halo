"""The experiment card names the training file, its size, and both scores."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from posttrain.launch import adapter_from_config, hub_repo_name
from posttrain.scripts.build_model_card import (
    TRAINING_CHART_PATH,
    build,
    default_card_title,
    describe_dataset,
    render_training_chart,
    write_card_artifacts,
)


def _comparison(run_id: str) -> dict:
    metric = {
        "per_seed": [{"seed": 1234, "baseline": 0.25, "trained": 0.75, "delta": 0.5}],
        "baseline_mean": 0.25,
        "trained_mean": 0.75,
        "delta_mean": 0.5,
    }
    return {
        "schema": "halo-comparison/v1",
        "run_id": run_id,
        "seeds": [1234],
        "repeats": 1,
        "limited": False,
        "settings": {
            "tasks_requested": ["insurance_fr"],
            "limit": None,
            "apply_chat_template": True,
            "num_fewshot_override": 0,
            "harness": "lm-eval",
            "lm_eval_version": "0.4.13",
            "halo_image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        },
        "tasks": {
            "insurance_fr": {
                "n": 11,
                "n_original": 11,
                "num_fewshot": 0,
                "version": 1.0,
                "parent": None,
                "subtasks": None,
                "metrics": {
                    "accuracy,none": metric,
                    "citation_faithfulness,none": {
                        "per_seed": [{"seed": 1234, "baseline": 0.1, "trained": 0.4, "delta": 0.3}],
                        "baseline_mean": 0.1,
                        "trained_mean": 0.4,
                        "delta_mean": 0.3,
                    },
                },
            }
        },
        "heldout_loss": {"base": 2.5, "trained": 0.2, "delta": -2.3},
    }


def _card_args(root: Path, **extra) -> argparse.Namespace:
    args = {
        "run_dir": str(root),
        "repo_id": "MSGEncrypted/ministral3-8b-instruct-insurance",
        "status": "experiment",
        "baseline": [],
        "comparison": str(root / "comparison.json"),
        "baseline_name": "Base model",
        "license": "apache-2.0",
        "language": ["fr"],
        "tag": [],
        "limitation": [],
        "title": "",
        "summary": "",
        "weights_bytes": 4096,
        "trackio_series": None,
        "offline": True,
        "out": "",
    }
    args.update(extra)
    return argparse.Namespace(**args)


def _write_run(root: Path, run_id: str) -> None:
    data = root / "train.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "a"}]}\n', encoding="utf-8")
    (root / "meta.json").write_text(json.dumps({
        "run_id": run_id,
        "method": "sft",
        "domain": "insurance",
        "student_id": "ministral3-8b-instruct",
        "track": "mistral",
        "halo_image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        "nproc": 1,
        "elapsed_sec": 236,
        "exit_code": 0,
        "config": "generated/ministral3-8b-instruct__insurance__sft.yaml",
    }), encoding="utf-8")
    (root / "training-config.yaml").write_text(
        "model_name_or_path: mistralai/Ministral-3-8B-Instruct-2512-BF16\n"
        "use_peft: true\n"
        "max_steps: 100\n"
        f"dataset:\n- {data}\n",
        encoding="utf-8",
    )
    (root / "comparison.json").write_text(json.dumps(_comparison(run_id)), encoding="utf-8")


class ModelCardTests(unittest.TestCase):
    def test_stack_card_uses_original_base_and_standalone_weights(self):
        run_id = "final"
        revision = "b" * 40
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_run(root, run_id)
            meta_file = root / "meta.json"
            meta = json.loads(meta_file.read_text())
            meta.update({
                "base_model": "org/base", "base_revision": revision, "method": "dpo",
                "adapter": "lora", "artifact_kind": "merged",
                "stages": [{"method": "sft", "adapter": "lora"}, {"method": "dpo", "adapter": "lora"}],
            })
            meta_file.write_text(json.dumps(meta))
            (root / "training-config.yaml").write_text("model_name_or_path: /runs/sft/merged\nuse_peft: true\n")
            card = build(_card_args(root))
        self.assertIn(f"https://huggingface.co/org/base/tree/{revision}", card)
        self.assertIn("sft (LoRA) → dpo (LoRA)", card)
        self.assertIn("Merged BF16 weights", card)
        self.assertIn("base_model_relation: finetune", card)
        self.assertNotIn("AutoPeftModel", card)

    def test_stack_card_renders_stages_and_intermediate_deltas(self):
        run_id = "final"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_run(root, run_id)
            sft_data = root / "sft.jsonl"
            dpo_data = root / "dpo.jsonl"
            sft_data.write_text('{"messages": []}\n', encoding="utf-8")
            dpo_data.write_text(
                '{"prompt": [], "chosen": [], "rejected": []}\n'
                '{"prompt": [], "chosen": [], "rejected": []}\n',
                encoding="utf-8",
            )
            meta = json.loads((root / "meta.json").read_text())
            meta.update({
                "base_model": "org/base",
                "base_revision": "a" * 40,
                "method": "dpo",
                "adapter": "lora",
                "artifact_kind": "merged",
                "stages": [
                    {"method": "sft", "adapter": "lora"},
                    {"method": "dpo", "adapter": "lora"},
                ],
            })
            (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            (root / "training-config-stage-0.yaml").write_text(
                "model_name_or_path: org/base\n"
                "use_peft: true\n"
                "learning_rate: 2.0e-4\n"
                f"dataset:\n- {sft_data}\n",
                encoding="utf-8",
            )
            (root / "training-config-stage-1.yaml").write_text(
                "model_name_or_path: /runs/sft/merged\n"
                "use_peft: true\n"
                "learning_rate: 5.0e-6\n"
                "beta: 0.1\n"
                f"dataset:\n- {dpo_data}\n",
                encoding="utf-8",
            )
            (root / "training-config.yaml").write_text(
                (root / "training-config-stage-1.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            comparison = _comparison(run_id)
            mid = {
                "per_seed": [{"seed": 1234, "baseline": 0.25, "trained": 0.5, "delta": 0.25}],
                "baseline_mean": 0.25,
                "trained_mean": 0.5,
                "delta_mean": 0.25,
            }
            final = {
                "per_seed": [{"seed": 1234, "baseline": 0.5, "trained": 0.75, "delta": 0.25}],
                "baseline_mean": 0.5,
                "trained_mean": 0.75,
                "delta_mean": 0.25,
            }
            block = {
                "schema": "halo-comparison/v1",
                "seeds": [1234],
                "repeats": 1,
                "limited": False,
                "settings": comparison["settings"],
                "tasks": {
                    "insurance_fr": {
                        **comparison["tasks"]["insurance_fr"],
                        "metrics": {"accuracy,none": mid},
                    }
                },
            }
            comparison["base_to_intermediate"] = block
            comparison["intermediate_to_final"] = {
                **block,
                "tasks": {
                    "insurance_fr": {
                        **comparison["tasks"]["insurance_fr"],
                        "metrics": {"accuracy,none": final},
                    }
                },
            }
            (root / "comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
            card = build(_card_args(root))
        self.assertIn("## Pipeline stages", card)
        self.assertIn("### Stage 1: Supervised fine-tuning (LoRA)", card)
        self.assertIn("### Stage 2: Direct preference optimization (LoRA)", card)
        self.assertIn("sft.jsonl", card)
        self.assertIn("dpo.jsonl", card)
        self.assertIn("0.0002", card)
        self.assertIn("5e-06", card)
        self.assertIn("### Base → after stage 1", card)
        self.assertIn("### After stage 1 → final", card)
        self.assertIn("0.5000", card)
        self.assertIn("+0.2500", card)
        # Outer base→final table still present.
        self.assertIn("0.7500", card)

    def test_local_dataset_records_rows_and_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text('{"messages": []}\n{"messages": []}\n', encoding="utf-8")
            described = describe_dataset(str(path))
        self.assertEqual(described["kind"], "local")
        self.assertEqual(described["rows"], 2)
        self.assertGreater(described["bytes"], 0)

    def test_budget_presets_separate_hub_repos(self):
        meta = {"student_id": "qwen4-35b-a3b", "domain": "cyber", "method": "sft", "adapter": "lora"}
        for preset in ("smoke", "pilot", "full"):
            meta["budget_preset"] = preset
            self.assertEqual(hub_repo_name(meta), f"qwen4-35b-a3b-cyber-sft-lora-{preset}")
            long_name = hub_repo_name(dict(meta, student_id="a" * 100))
            self.assertLessEqual(len(long_name), 96)
            self.assertTrue(long_name.endswith(f"-{preset}"))

    def test_data_sources_separate_hub_repos(self):
        meta = {"student_id": "ministral3-8b-instruct", "domain": "cyber", "method": "sft", "adapter": "lora"}
        names = {
            hub_repo_name(dict(meta, data_source=source, budget_preset="smoke"))
            for source in (None, "synth-only", "hf-synth-train", "hf-synth-train-eval")
        }
        self.assertEqual(names, {
            "ministral3-8b-instruct-cyber-sft-lora-smoke",
            "ministral3-8b-instruct-cyber-sft-lora-synth-only-smoke",
            "ministral3-8b-instruct-cyber-sft-lora-hf-synth-train-smoke",
            "ministral3-8b-instruct-cyber-sft-lora-hf-synth-train-eval-smoke",
        })

    def test_hub_slug_includes_method_and_adapter(self):
        self.assertEqual(
            hub_repo_name({"student_id": "ministral3-8b-instruct", "domain": "insurance", "run_id": "x@y"}),
            "ministral3-8b-instruct-insurance",
        )
        self.assertEqual(
            hub_repo_name({
                "student_id": "ministral3-8b-instruct",
                "domain": "insurance",
                "method": "sft",
                "run_id": "x@y",
            }, config={"use_peft": True}),
            "ministral3-8b-instruct-insurance-sft-lora",
        )
        self.assertEqual(
            hub_repo_name({
                "student_id": "ministral3-8b-instruct",
                "domain": "insurance",
                "method": "sft",
                "run_id": "x@y",
            }, config={"use_peft": True, "load_in_4bit": True}),
            "ministral3-8b-instruct-insurance-sft-qlora",
        )
        self.assertEqual(
            hub_repo_name({
                "student_id": "ministral3-8b-instruct",
                "domain": "insurance",
                "run_id": "x@y",
            }, stages=[
                {"method": "sft", "adapter": "lora"},
                {"method": "dpo", "adapter": "lora"},
            ]),
            "ministral3-8b-instruct-insurance-sft-lora-dpo-lora",
        )
        self.assertEqual(
            hub_repo_name({"run_id": "mistral-20261210t220931z-40415ee0@20261210T221342Z"}),
            "halo-mistral-20261210t220931z-40415ee0-20261210t221342z",
        )
        self.assertEqual(adapter_from_config({"use_peft": False}), "full")
        self.assertEqual(adapter_from_config({"use_peft": True, "load_in_8bit": True}), "qlora")

    def test_card_shows_dataset_size_and_both_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "ministral3-8b-instruct__insurance__sft@20261210T000745Z"
            _write_run(root, run_id)
            card = build(_card_args(root))
        self.assertIn("ministral3-8b-instruct · insurance", card)
        self.assertLess(card.index("## Results"), card.index("## Training data"))
        self.assertLess(card.index("## Results"), card.index("## Usage"))
        self.assertIn("train.jsonl", card)
        self.assertIn("| 1 |", card)
        self.assertIn("0.7500", card)
        self.assertIn("0.2500", card)
        self.assertIn("+0.5000", card)
        self.assertIn("2.5000", card)
        self.assertIn("0.2000", card)
        self.assertIn("4.0 KiB", card)
        self.assertIn("model-index", card)
        self.assertIn("accuracy", card)
        self.assertIn("--max-steps 100", card)
        self.assertIn("citation_faithfulness", card)
        self.assertIn("0.4000", card)
        self.assertIn("0.1000", card)
        self.assertNotIn("Training curves", card)
        self.assertIn("lora", card)
        self.assertIn("Supervised fine-tuning (LoRA)", card)
        self.assertEqual(
            default_card_title(
                {"student_id": "ministral3-8b-instruct", "domain": "insurance"},
                "MSGEncrypted/other",
            ),
            "ministral3-8b-instruct · insurance",
        )
        self.assertEqual(
            default_card_title(
                {
                    "student_id": "ministral3-8b-instruct",
                    "domain": "insurance",
                    "method": "sft",
                    "adapter": "qlora",
                },
                "MSGEncrypted/other",
            ),
            "ministral3-8b-instruct · insurance · sft · qlora",
        )

    def test_qlora_card_tag_and_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "ministral3-8b-instruct__insurance__sft__qlora@20261210T000745Z"
            _write_run(root, run_id)
            data = root / "train.jsonl"
            (root / "training-config.yaml").write_text(
                "model_name_or_path: mistralai/Ministral-3-8B-Instruct-2512-BF16\n"
                "use_peft: true\n"
                "load_in_4bit: true\n"
                "max_steps: 100\n"
                f"dataset:\n- {data}\n",
                encoding="utf-8",
            )
            card = build(_card_args(root))
        self.assertIn("qlora", card)
        self.assertIn("Supervised fine-tuning (QLoRA)", card)
        self.assertIn("QLoRA adapter", card)

    def test_card_embeds_trackio_chart(self):
        series = {
            "loss": [{"step": 0, "value": 2.0}, {"step": 10, "value": 1.0}],
            "eval_loss": [{"step": 0, "value": 2.5}, {"step": 10, "value": 1.2}],
            "last_step_tokens_per_second": 1234.5,
            "peak_allocated_gb": 18.25,
        }
        png = render_training_chart(series)
        self.assertIsNotNone(png)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIsNone(render_training_chart({"loss": [], "eval_loss": []}))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "ministral3-8b-instruct__insurance__sft@20261210T000745Z"
            _write_run(root, run_id)
            card_path, chart_path = write_card_artifacts(
                _card_args(root, trackio_series=series),
                out=root / "README.md",
            )
            card = card_path.read_text(encoding="utf-8")
            self.assertIn("## Training curves", card)
            self.assertIn(TRAINING_CHART_PATH, card)
            self.assertIn("1,234", card)
            self.assertIn("18.2 GiB", card)
            self.assertIsNotNone(chart_path)
            self.assertEqual(chart_path, root / TRAINING_CHART_PATH)
            self.assertTrue(chart_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
