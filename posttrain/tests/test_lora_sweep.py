"""Exercise LoRA trial independence without a model download or GPU."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from posttrain.lora_sweep import InitialState, run_trials, validate_sweep


class SweepTests(unittest.TestCase):
    def test_refuses_incompatible_trials(self):
        recipe = dict(model_name_or_path="Qwen/Qwen4-35B-A3B", text_only_model=True, use_peft=True,
                      moe_balancing="none")
        self.assertEqual(validate_sweep(recipe, "1e-4,2e-4", "sft", 1, ""), [0.0001, 0.0002])
        for extra in ({"use_peft": False}, {"packing": True}, {"load_in_4bit": True}, {"push_to_hub": True}):
            with self.assertRaises(ValueError):
                validate_sweep({**recipe, **extra}, "1e-4,2e-4", "sft", 1, "")
        for invalid in ("nan,1", "1", "0,1", "1,inf"):
            with self.assertRaises(ValueError):
                validate_sweep(recipe, invalid, "sft", 1, "")

    def test_new_trainer_per_rate_with_identical_initial_weights(self):
        import torch
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(torch.nn.Sequential(torch.nn.Linear(4, 4)), LoraConfig(r=2, target_modules=["0"]))
        model.register_buffer("counter", torch.zeros(1))
        starts = []
        trainers = []
        sft = Mock()
        sft.distributed_trainer_kwargs.return_value = {}

        def construct(**kwargs):
            trainer = SimpleNamespace(model=kwargs["model"], args=kwargs["args"], save_model=Mock(),
                                      save_state=Mock(), state=SimpleNamespace(global_step=1, log_history=[]))
            trainers.append(trainer)
            return trainer

        def step(trainer, context, method_name):
            self.assertIs(trainer.model, model)
            self.assertEqual(model.counter.item(), 0)
            self.assertTrue(all(param.grad is None for param in model.parameters()))
            starts.append([p.detach().clone() for p in model.parameters()])
            model.counter.add_(1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=trainer.args.learning_rate)
            model(torch.ones(1, 4)).sum().backward()
            optimizer.step()

        sft.DistributedSFTTrainer.side_effect = construct
        sft.run_trainer.side_effect = step
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(output_dir=tmp, seed=42, run_name="trial")
            run_trials(sft, torch.manual_seed, [0.01, 0.02], Mock(), cfg, Mock(), model,
                       None, None, None, None, None)
            summary = json.loads((Path(tmp) / "trials.json").read_text())
            self.assertEqual([row["learning_rate"] for row in summary], [0.01, 0.02])
            self.assertNotEqual(summary[0]["output_dir"], summary[1]["output_dir"])
            self.assertEqual(len(trainers), 2)
            for before, after in zip(*starts, strict=True):
                self.assertTrue(torch.equal(before, after))
            state = InitialState(model)
            with torch.no_grad():
                next(p for p in model.parameters() if not p.requires_grad).add_(1)
            with self.assertRaisesRegex(RuntimeError, "Frozen parameter changed"):
                state.restore(model)
