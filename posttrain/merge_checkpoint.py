"""Merge a Halo run's LoRA adapter into a bf16 copy of its base, or pass a full checkpoint through."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from posttrain.layout import REPO_ROOT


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


def merge_or_copy_checkpoint(run_dir: Path, *, base_revision: str | None = None) -> Path:
    """Return a bf16 directory ready as the next stage's ``model_name_or_path``.

    An adapter merges into its Hub (or prior) base once under ``run_dir/merged/``.
    A full fine-tune checkpoint is returned as saved.

    Qwen4 text-only adapters use the in-memory merge (no ``--streaming``). Streaming
    refuses ``text_only_model`` adapters over the composite base.
    """
    model_dir = find_model_dir(run_dir / "output")
    adapter_cfg = model_dir / "adapter_config.json"
    if not adapter_cfg.is_file():
        return model_dir

    name = f"{model_dir.name}-{base_revision}" if base_revision else model_dir.name
    merged = run_dir / "merged" / name
    if (merged / "config.json").is_file():
        return merged

    merged.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=merged.parent) as temp:
        staging = Path(temp) / "model"
        cmd = [
            sys.executable,
            "-m",
            "scripts.after_training.merge_peft_adapters",
            "--adapter_dir",
            str(model_dir),
            "--output_dir",
            str(staging),
            "--dtype",
            "bfloat16",
        ]
        if base_revision:
            cmd.extend(["--base_revision", base_revision])
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
        if not (staging / "config.json").is_file():
            raise RuntimeError(f"Halo did not write a model config for {model_dir}")
        try:
            staging.rename(merged)
        except OSError:
            if not (merged / "config.json").is_file():
                raise
    return merged
