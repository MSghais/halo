"""Patch Halo knobs into a composed recipe and print a launch variant slug."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import re
import sys
from importlib.metadata import version
from pathlib import Path

import yaml

_FIELD_MAP = {
    "learning_rate": "learning_rate",
    "lora_r": "lora_r",
    "lora_alpha": "lora_alpha",
    "max_length": "max_length",
    "num_train_epochs": "num_train_epochs",
    "seed": "seed",
    "per_device_train_batch_size": "per_device_train_batch_size",
    "gradient_accumulation_steps": "gradient_accumulation_steps",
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
    if field == "per_device_train_batch_size":
        return f"bs{int(value)}"
    if field == "gradient_accumulation_steps":
        return f"ga{int(value)}"
    raise ValueError(f"unsupported field: {field}")


def _length_profile(files, tokenizer, field):
    lengths = []
    for path in files:
        with path.open(encoding="utf-8") as rows:
            for number, line in enumerate(rows, 1):
                if not line.strip():
                    continue
                messages = json.loads(line).get(field)
                if not isinstance(messages, list) or not messages or any(
                    not isinstance(turn, dict) or not isinstance(turn.get("content"), str)
                    or turn.get("tool_calls") for turn in messages
                ):
                    raise ValueError(f"{path}:{number}: auto length requires plain text chat messages")
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                ids = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
                # Halo closes an open assistant turn. Leave room for its terminator.
                lengths.append(len(ids) + int(tokenizer.eos_token_id not in ids[-2:]))
    if not lengths:
        raise ValueError("auto length found no conversations")
    lengths.sort()
    return {"rows": len(lengths), "p95": lengths[(95 * len(lengths) - 1) // 100], "longest": lengths[-1]}


def _auto_length(cfg):
    """Resolve the same Hub revision for the tokenizer, context limit and training."""
    from huggingface_hub import hf_hub_download

    model = cfg.get("model_name_or_path")
    if model != "Qwen/Qwen4-35B-A3B" or any(cfg.get(k) for k in (
        "packing", "chat_template", "system_prompt", "tools_field", "reasoning_effort_field", "interleaved_thinking"
    )):
        raise ValueError("auto length requires unpacked Qwen4 SFT with the stock chat template")
    root = Path(__file__).resolve().parents[2]
    sources = cfg.get("dataset")
    sources = [sources] if isinstance(sources, str) else sources
    if not isinstance(sources, list) or not sources or not all(isinstance(s, str) for s in sources):
        raise ValueError("auto length requires local JSONL input")
    files = [root / source for source in sources]
    if not all(path.is_file() and path.suffix == ".jsonl" for path in files):
        raise ValueError("auto length requires local JSONL input")
    config = Path(hf_hub_download(model, "config.json", revision=cfg.get("model_revision") or "main"))
    revision = config.parent.name
    limit = json.loads(config.read_text())["text_config"]["max_position_embeddings"]
    field = cfg.get("conversation_field", "messages")
    subfolder = cfg.get("tokenizer_subfolder", "")
    hashes = []
    for path in files:
        with path.open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
    inputs = [1, model, revision, subfolder, version("transformers"), field, hashes]
    key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
    directory = root / "posttrain/runs/length-profiles"
    cache = directory / f"{key}.json"
    if cache.exists():
        profile = json.loads(cache.read_text())
        print("Reusing cached length profile", file=sys.stderr)
    else:
        from transformers import AutoTokenizer

        print("Measuring Qwen4 chat lengths on local CPU...", file=sys.stderr)
        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, subfolder=subfolder, trust_remote_code=False)
        profile = _length_profile(files, tokenizer, field)
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as tmp:
            json.dump(profile, tmp)
        Path(tmp.name).replace(cache)
    longest = profile["longest"]
    if longest > limit:
        raise ValueError(f"longest conversation ({longest}) exceeds model context ({limit})")
    length = min(limit, 1 << (longest - 1).bit_length())
    print(f"Auto length: {profile['rows']} rows, p95={profile['p95']}, longest={longest}, "
          f"max_length={length}, model context={limit}", file=sys.stderr)
    return length, revision


def patch_recipe(
    path: Path,
    *,
    learning_rate: float | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    max_length: int | str | None = None,
    num_train_epochs: float | None = None,
    seed: int | None = None,
    per_device_train_batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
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
    auto = max_length == "auto"
    if auto:
        max_length, revision = _auto_length(cfg)
        cfg["model_revision"] = revision
    if max_length is not None:
        if not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length must be a positive integer or auto")
        updates["max_length"] = max_length
    if num_train_epochs is not None:
        updates["num_train_epochs"] = num_train_epochs
    if seed is not None:
        updates["seed"] = seed
    for field, value in (
        ("per_device_train_batch_size", per_device_train_batch_size),
        ("gradient_accumulation_steps", gradient_accumulation_steps),
    ):
        if value is not None:
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
            updates[field] = value

    if not updates:
        return ""

    peft = bool(cfg.get("use_peft", False))
    if not peft and ("lora_r" in updates or "lora_alpha" in updates):
        raise ValueError("lora_r / lora_alpha require a LoRA or QLoRA recipe (use_peft: true)")

    changed: list[str] = []
    for field, value in updates.items():
        if cfg.get(field) != value or (field == "max_length" and auto):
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
    parser.add_argument("--max-length", type=lambda s: s if s == "auto" else int(s), default=None)
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--per-device-train-batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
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
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    sys.stdout.write(slug + "\n")


if __name__ == "__main__":
    main()
