"""Merge a Halo run's LoRA adapter into a bf16 copy of its base, or pass a full checkpoint through."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def find_model_dir(output: Path) -> Path:
    """Final save in output/, else the newest checkpoint-N/."""
    markers = ("adapter_config.json", "config.json")
    ckpts = sorted(
        (p for p in output.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()),
        key=lambda p: int(p.name.split("-")[-1]),
        reverse=True,
    )
    for directory in [output, *ckpts]:
        if any((directory / marker).is_file() for marker in markers):
            return directory
    raise FileNotFoundError(f"no adapter_config.json / config.json under {output}")


def merge_or_copy_checkpoint(run_dir: Path) -> Path:
    """Return a bf16 directory ready as the next stage's ``model_name_or_path``.

    An adapter merges into its Hub (or prior) base once under ``run_dir/merged/``.
    A full fine-tune checkpoint is returned as saved.
    """
    import torch  # noqa: PLC0415 — Halo / eval image
    import transformers  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415

    model_dir = find_model_dir(run_dir / "output")
    adapter_cfg = model_dir / "adapter_config.json"
    if not adapter_cfg.is_file():
        return model_dir

    merged = run_dir / "merged" / model_dir.name
    if (merged / "config.json").is_file():
        return merged

    base = json.loads(adapter_cfg.read_text(encoding="utf-8"))["base_model_name_or_path"]
    model_type = transformers.AutoConfig.from_pretrained(base).model_type
    model_cls = (
        transformers.Mistral3ForConditionalGeneration
        if model_type == "mistral3"
        else transformers.AutoModelForCausalLM
    )
    model = PeftModel.from_pretrained(
        model_cls.from_pretrained(base, torch_dtype=torch.bfloat16),
        str(model_dir),
    )
    staging = merged.with_name(f"{merged.name}.partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.parent.mkdir(parents=True, exist_ok=True)
    model.merge_and_unload().save_pretrained(staging, safe_serialization=True)
    transformers.AutoProcessor.from_pretrained(base).save_pretrained(staging)
    if (model_dir / "tokenizer_config.json").is_file():
        transformers.AutoTokenizer.from_pretrained(model_dir).save_pretrained(staging)
    staging.rename(merged)
    return merged
