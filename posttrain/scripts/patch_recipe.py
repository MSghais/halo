"""Patch Halo knobs into a composed recipe and print a launch variant slug."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

_FIELD_MAP = {
    "learning_rate": "learning_rate",
    "lora_r": "lora_r",
    "lora_alpha": "lora_alpha",
    "max_length": "max_length",
    "num_train_epochs": "num_train_epochs",
    "seed": "seed",
}
_VARIANT_RE = re.compile(r"[a-z0-9][a-z0-9.-]*")


def _format_lr(value: float) -> str:
    text = f"{value:.12g}".lower().replace("+", "")
    return text.replace("e-0", "e-").replace("e+", "e")


def _slug_part(field: str, value: object) -> str:
    if field == "learning_rate":
        return f"lr{_format_lr(float(value))}"
    if field == "lora_r":
        return f"r{int(value)}"
    if field == "lora_alpha":
        return f"a{int(value)}"
    if field == "max_length":
        return f"len{int(value)}"
    if field == "num_train_epochs":
        epochs = float(value)
        text = f"{epochs:g}".replace(".", "p")
        return f"ep{text}"
    if field == "seed":
        return f"seed{int(value)}"
    raise ValueError(f"unsupported field: {field}")


def patch_recipe(
    path: Path,
    *,
    learning_rate: float | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    max_length: int | None = None,
    num_train_epochs: float | None = None,
    seed: int | None = None,
) -> str:
    """Apply set knobs to ``path`` and return a variant slug (empty when unchanged)."""
    raw = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw)
    if not isinstance(cfg, dict):
        raise ValueError(f"recipe must be a mapping: {path}")

    updates: dict[str, object] = {}
    if learning_rate is not None:
        updates["learning_rate"] = learning_rate
    if lora_r is not None:
        updates["lora_r"] = lora_r
    if lora_alpha is not None:
        updates["lora_alpha"] = lora_alpha
    if max_length is not None:
        updates["max_length"] = max_length
    if num_train_epochs is not None:
        updates["num_train_epochs"] = num_train_epochs
    if seed is not None:
        updates["seed"] = seed

    if not updates:
        return ""

    peft = bool(cfg.get("use_peft", False))
    if not peft and ("lora_r" in updates or "lora_alpha" in updates):
        raise ValueError("lora_r / lora_alpha require a LoRA or QLoRA recipe (use_peft: true)")

    changed: list[str] = []
    for field, value in updates.items():
        if cfg.get(field) != value:
            cfg[field] = value
            changed.append(_slug_part(field, value))

    if not changed:
        return ""

    # Keep a leading comment block from compose when present.
    header = ""
    if raw.startswith("#"):
        lines = raw.splitlines(keepends=True)
        cut = 0
        for line in lines:
            if line.startswith("#"):
                cut += len(line)
            else:
                break
        header = raw[:cut]
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    slug = "-".join(changed)
    if not _VARIANT_RE.fullmatch(slug):
        raise ValueError(f"variant slug {slug!r} is not a valid Halo arm suffix")
    return slug


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="path to a composed Halo YAML")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    try:
        slug = patch_recipe(
            args.recipe,
            learning_rate=args.learning_rate,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_length=args.max_length,
            num_train_epochs=args.num_train_epochs,
            seed=args.seed,
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    sys.stdout.write(slug + "\n")


if __name__ == "__main__":
    main()
