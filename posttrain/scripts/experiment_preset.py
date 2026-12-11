"""Resolve a domain's experiment budget for the Modal command helper."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

POSTTRAIN_DIR = Path(__file__).resolve().parents[1]


def resolve_preset(track: str, domain: str, preset: str) -> list[str]:
    """Return validated steps, row caps and eval spec, or raise ValueError."""
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", value) for value in (track, domain, preset)):
        raise ValueError("track, domain and preset must be names, not paths")
    path = POSTTRAIN_DIR / "tracks" / track / "presets" / f"{domain}.yaml"
    if not path.is_file():
        raise ValueError(f"no experiment presets for {track}/{domain}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"domain", "eval_spec", "presets"}:
        raise ValueError(f"invalid preset configuration: {path}")
    if config["domain"] != domain:
        raise ValueError("preset domain must match --domain")
    presets = config["presets"]
    if not isinstance(presets, dict) or preset not in presets:
        raise ValueError(f"unknown preset {preset!r} for {track}/{domain}")
    budget = presets[preset]
    fields = ("steps", "train_limit", "heldout_limit", "eval_limit")
    if not isinstance(budget, dict) or set(budget) != set(fields):
        raise ValueError(f"preset {preset!r} must declare {', '.join(fields)}")
    for field in fields:
        value = budget[field]
        if field != "steps" and value == "full":
            continue
        if type(value) is not int or value < 0:
            raise ValueError(f"{field} must be a nonnegative integer" + (" or full" if field != "steps" else ""))
    spec = config["eval_spec"]
    if not isinstance(spec, str) or "\n" in spec or "\r" in spec:
        raise ValueError("eval_spec must be a path on one line")
    target = (POSTTRAIN_DIR / spec).resolve()
    if not target.is_relative_to(POSTTRAIN_DIR) or not target.is_file():
        raise ValueError("eval_spec must name an existing file inside posttrain/")
    return [str(budget[field]) for field in fields] + [spec]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--preset", required=True)
    args = parser.parse_args()
    try:
        values = resolve_preset(args.track, args.domain, args.preset)
    except (ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    sys.stdout.write("\n".join(values) + "\n")


if __name__ == "__main__":
    main()
