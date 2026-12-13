"""Single-GPU Qwen4 LoRA learning-rate trials using the Halo image's SFT implementation."""

from __future__ import annotations

import copy
import gc
import json
import math
import sys
from pathlib import Path

from posttrain.launch import adapter_from_config


def validate_sweep(recipe, values, method, nproc, overrides):
    rates = [float(item) for item in values.split(",")]
    if len(rates) < 2 or not all(math.isfinite(rate) and rate > 0 for rate in rates):
        raise ValueError("sweep-lrs requires at least two finite positive learning rates")
    if (method != "sft" or nproc != 1 or overrides or adapter_from_config(recipe) != "lora"
            or recipe.get("model_name_or_path") != "Qwen/Qwen4-35B-A3B"
            or not recipe.get("text_only_model") or recipe.get("moe_balancing") != "none"
            or any(recipe.get(key) for key in (
                "packing", "padding_free", "tree_packing", "lora_modules_to_save",
                "resume_from_checkpoint", "init_from_scratch", "push_to_hub", "token_sources",
            ))):
        raise ValueError("sweep requires single-GPU Qwen4 text-only SFT LoRA without packing or overrides")
    return rates


class InitialState:
    """Hold only adapters and buffers. Refuse to continue if frozen parameters changed."""

    def __init__(self, model):
        self.trainable = {}
        self.frozen = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                if ".lora_A." not in name and ".lora_B." not in name:
                    raise ValueError(f"Unexpected trainable parameter {name}")
                self.trainable[name] = param.detach().clone()
            else:
                self.frozen[name] = (id(param), param._version)
        if not self.trainable:
            raise ValueError("No trainable LoRA weights")
        self.buffers = {name: buf.detach().clone() for name, buf in model.named_buffers()}

    def restore(self, model):
        import torch

        model.zero_grad(set_to_none=True)
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        if set(params) != self.frozen.keys() | self.trainable.keys() or buffers.keys() != self.buffers.keys():
            raise RuntimeError("Model structure changed between trials")
        with torch.no_grad():
            for name, param in params.items():
                if name in self.frozen:
                    if param.requires_grad or (id(param), param._version) != self.frozen[name]:
                        raise RuntimeError(f"Frozen parameter changed: {name}")
                else:
                    if not param.requires_grad:
                        raise RuntimeError(f"LoRA parameter was frozen: {name}")
                    param.copy_(self.trainable[name])
            for name, buf in buffers.items():
                buf.copy_(self.buffers[name])
        model.train()


def run(rates):
    from scripts.training import sft
    from transformers import set_seed

    args, cfg, model_args, dist = sft.parse_script_args(
        sft.SFTScriptArguments, sft.SFTConfig, sft.ModelArguments, sft.ParallelismArguments
    )
    sft.reject_unsupported_sft_data_options(cfg, dist)
    sft.reject_trl_dataset_prep_args("Halo SFT sweep", cfg, render_remedy="use raw chat rows")
    context = sft.init_training_script(
        args, cfg, model_args, dist, script_prefix="sft", trainer_cls=sft.DistributedSFTTrainer
    )
    if context.resume_checkpoint or cfg.report_to or cfg.push_to_hub:
        raise ValueError("Sweeps require fresh local outputs with reporting and Hub uploads disabled")
    parallel = context.parallelism_config
    (ds, baked), sharded = sft.load_script_datasets(
        args, parallel, loader=sft.load_datasets_auto, conversation_field=args.conversation_field
    )
    if baked or sharded or sft.resolve_vlm_run(args, model_args, ds, text_only_model=True):
        raise ValueError("Sweeps require raw, unsharded chat data")
    plan = sft.plan_row_attention(
        model_args, cfg, sinks_policy=sft.SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks)
    )
    policy = sft.load_policy_model(context, cfg, model_args, args, vlm_run=False, attn_default=plan.attn_default)
    model = policy.model
    tokenizer = sft.apply_max_length(cfg, args, model, policy.tokenizer)
    processor = sft.install_resolved_tokenizer(policy.processing_class, tokenizer)
    sft.apply_text_path_padding_side(tokenizer, False)
    peft = sft.configure_adapter_training(args, model, model_args, "CAUSAL_LM")
    sft.apply_vision_options(args, model, model_args, processor, is_vlm=False)
    train, test, _, collator = sft._prepare_text_data(
        ds, None, args, cfg, model_args, processor, tokenizer, parallel, model.config, model.generation_config
    )
    sft.disable_trl_dataset_prep(cfg)
    run_trials(sft, set_seed, rates, args, cfg, context, model, peft, processor, train, test, collator)


def run_trials(sft, set_seed, rates, args, cfg, context, model, peft, processor, train, test, collator):
    """Keep the wrapped model resident, with a new trainer, scheduler and optimizer per rate."""
    parallel = context.parallelism_config
    root = Path(cfg.output_dir)
    trials = []
    initial = None
    for index, rate in enumerate(rates):
        trial = copy.copy(cfg)
        trial.learning_rate = rate
        trial.output_dir = str(root / f"trial-{index:03d}")
        trial.run_name = f"{cfg.run_name}-trial-{index:03d}"
        set_seed(trial.seed)
        callbacks = sft.configure_balancing_and_build_callbacks(args, trial, model, context)
        trainer = sft.DistributedSFTTrainer(
            model=model, args=trial, train_dataset=train, eval_dataset=test, processing_class=processor,
            peft_config=peft if initial is None else None, data_collator=collator, callbacks=callbacks,
            **sft.distributed_trainer_kwargs(args, parallel, dataset_presharded=False),
        )
        model = trainer.model
        if initial is None:
            initial = InitialState(model)
        else:
            initial.restore(model)
        set_seed(trial.seed)
        sft.run_trainer(trainer, context, method_name="SFT")
        trainer.save_model(trial.output_dir)
        trainer.save_state()
        trials.append({"learning_rate": rate, "output_dir": trial.output_dir, "steps": trainer.state.global_step,
                       "evaluations": [row for row in trainer.state.log_history if "eval_loss" in row]})
        (root / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
        initial.restore(model)
        del trainer, callbacks
        gc.collect()


if __name__ == "__main__":
    from scripts.training.sft import with_distributed_teardown

    rates = [float(item) for item in sys.argv.pop(1).split(",")]
    with_distributed_teardown(run)(rates)
