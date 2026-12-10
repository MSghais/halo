"""The experiment card names the training file, its size, and both scores."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from posttrain.scripts.build_model_card import build, describe_dataset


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


class ModelCardTests(unittest.TestCase):
    def test_local_dataset_records_rows_and_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text('{"messages": []}\n{"messages": []}\n', encoding="utf-8")
            described = describe_dataset(str(path))
        self.assertEqual(described["kind"], "local")
        self.assertEqual(described["rows"], 2)
        self.assertGreater(described["bytes"], 0)

    def test_card_shows_dataset_size_and_both_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "train.jsonl"
            data.write_text('{"messages": [{"role": "user", "content": "a"}]}\n', encoding="utf-8")
            run_id = "ministral3-8b-instruct__insurance__sft@20261210T000745Z"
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
            card = build(argparse.Namespace(
                run_dir=str(root),
                repo_id="MSGEncrypted/example",
                status="experiment",
                baseline=[],
                comparison=str(root / "comparison.json"),
                baseline_name="Base model",
                license="apache-2.0",
                language=["fr"],
                tag=[],
                limitation=[],
                title="",
                summary="",
                weights_bytes=4096,
                offline=True,
                out="",
            ))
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
