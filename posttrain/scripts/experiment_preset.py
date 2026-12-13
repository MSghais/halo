"""Resolve a domain's experiment budget for the Modal command helper."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from posttrain.experiments import STACK_FIRST_METHODS, STACK_SECOND_METHODS, stack_method_refusal

POSTTRAIN_DIR = Path(__file__).resolve().parents[1]

_BUDGET_REQUIRED = ("steps", "train_limit", "heldout_limit")
_BUDGET_OPTIONAL = frozenset({"eval_spec"})
_STACK_REQUIRED = ("train_limit", "heldout_limit", "adapter", "stages")
_STACK_OPTIONAL = frozenset({"eval_spec"})
_STAGE_REQUIRED = ("method", "data", "steps")
_ADAPTERS = frozenset({"lora", "qlora", "full"})
_DATA_SOURCES = frozenset({"catalog", "synth"})


def _require_names(track: str, domain: str, preset: str) -> None:
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", value) for value in (track, domain, preset)):
        raise ValueError("track, domain and preset must be names, not paths")


def _load_config(track: str, domain: str) -> dict:
    path = POSTTRAIN_DIR / "tracks" / track / "presets" / f"{domain}.yaml"
    if not path.is_file():
        raise ValueError(f"no experiment presets for {track}/{domain}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"domain", "eval_spec", "presets"}:
        raise ValueError(f"invalid preset configuration: {path}")
    if config["domain"] != domain:
        raise ValueError("preset domain must match --domain")
    return config


def _validate_eval_spec(spec: str) -> str:
    if not isinstance(spec, str) or "\n" in spec or "\r" in spec:
        raise ValueError("eval_spec must be a path on one line")
    target = (POSTTRAIN_DIR / spec).resolve()
    if not target.is_relative_to(POSTTRAIN_DIR) or not target.is_file():
        raise ValueError("eval_spec must name an existing file inside posttrain/")
    return spec


def _validate_limit(field: str, value: object, *, allow_full: bool = True) -> object:
    if allow_full and value == "full":
        return value
    if type(value) is not int or value < 0:
        raise ValueError(
            f"{field} must be a nonnegative integer" + (" or full" if allow_full else "")
        )
    return value


def _validate_budget(name: str, budget: dict) -> dict:
    if not isinstance(budget, dict):
        raise ValueError(f"preset {name!r} must be a mapping")
    keys = set(budget)
    if not set(_BUDGET_REQUIRED) <= keys or keys - set(_BUDGET_REQUIRED) - _BUDGET_OPTIONAL:
        raise ValueError(
            f"preset {name!r} must declare {', '.join(_BUDGET_REQUIRED)} "
            f"(optional eval_spec); got {sorted(keys)}"
        )
    out = {}
    for field in _BUDGET_REQUIRED:
        out[field] = _validate_limit(field, budget[field], allow_full=field != "steps")
    if "eval_spec" in budget:
        out["eval_spec"] = _validate_eval_spec(budget["eval_spec"])
    return out


def _validate_stage(index: int, stage: object, *, default_adapter: str) -> dict:
    if not isinstance(stage, dict):
        raise ValueError(f"stages[{index}] must be a mapping")
    allowed = set(_STAGE_REQUIRED) | {"adapter"}
    if not set(stage) <= allowed or not set(_STAGE_REQUIRED) <= set(stage):
        raise ValueError(
            f"stages[{index}] must declare method, data, steps "
            f"(optional adapter); got {sorted(stage)}"
        )
    method = stage["method"]
    data = stage["data"]
    steps = stage["steps"]
    if method not in STACK_FIRST_METHODS | STACK_SECOND_METHODS:
        allowed = ", ".join(sorted(STACK_FIRST_METHODS | STACK_SECOND_METHODS))
        raise ValueError(f"stages[{index}].method must be one of {allowed}")
    if data not in _DATA_SOURCES:
        raise ValueError(f"stages[{index}].data must be catalog or synth")
    if type(steps) is not int or steps < 0:
        raise ValueError(f"stages[{index}].steps must be a nonnegative integer")
    adapter = stage.get("adapter", default_adapter)
    if adapter not in _ADAPTERS:
        raise ValueError(f"stages[{index}].adapter must be lora, qlora, or full")
    return {"method": method, "data": data, "steps": steps, "adapter": adapter}


def _validate_stack(name: str, budget: dict) -> dict:
    if not isinstance(budget, dict):
        raise ValueError(f"stack preset {name!r} must be a mapping")
    keys = set(budget)
    if not set(_STACK_REQUIRED) <= keys or keys - set(_STACK_REQUIRED) - _STACK_OPTIONAL:
        raise ValueError(
            f"stack preset {name!r} must declare {', '.join(_STACK_REQUIRED)} "
            f"(optional eval_spec); got {sorted(keys)}"
        )
    adapter = budget["adapter"]
    if adapter not in _ADAPTERS:
        raise ValueError(f"adapter must be lora, qlora, or full")
    stages_raw = budget["stages"]
    if not isinstance(stages_raw, list) or len(stages_raw) != 2:
        raise ValueError(f"stack preset {name!r} must declare exactly two stages")
    stages = [_validate_stage(i, stage, default_adapter=adapter) for i, stage in enumerate(stages_raw)]
    for index, stage in enumerate(stages):
        if message := stack_method_refusal(index, stage["method"]):
            raise ValueError(message)
    for stage in stages:
        if "sdpg" in stage or stage["method"] == "grpo/online":
            raise ValueError("online GRPO / OPD stages are not supported yet")
    out = {
        "train_limit": _validate_limit("train_limit", budget["train_limit"]),
        "heldout_limit": _validate_limit("heldout_limit", budget["heldout_limit"]),
        "adapter": adapter,
        "stages": stages,
    }
    if "eval_spec" in budget:
        out["eval_spec"] = _validate_eval_spec(budget["eval_spec"])
    return out


def load_preset(track: str, domain: str, preset: str) -> dict:
    """Return a validated budget or stack preset with eval_spec."""
    _require_names(track, domain, preset)
    config = _load_config(track, domain)
    presets = config["presets"]
    if not isinstance(presets, dict) or preset not in presets:
        raise ValueError(f"unknown preset {preset!r} for {track}/{domain}")
    budget = presets[preset]
    default_spec = _validate_eval_spec(config["eval_spec"])
    if isinstance(budget, dict) and "stages" in budget:
        stack = _validate_stack(preset, budget)
        return {
            "kind": "stack",
            "eval_spec": stack.pop("eval_spec", default_spec),
            **stack,
        }
    validated = _validate_budget(preset, budget)
    return {
        "kind": "budget",
        "eval_spec": validated.pop("eval_spec", default_spec),
        **validated,
    }


def resolve_preset(track: str, domain: str, preset: str) -> list[str]:
    """Return validated steps, row caps and eval spec for a budget preset."""
    loaded = load_preset(track, domain, preset)
    if loaded["kind"] != "budget":
        raise ValueError(f"preset {preset!r} is a stack; use load_preset")
    return [str(loaded[field]) for field in _BUDGET_REQUIRED] + [loaded["eval_spec"]]


def format_shell(loaded: dict) -> str:
    """Emit key=value lines the Modal helper can source."""
    lines = [f"kind={loaded['kind']}", f"eval_spec={loaded['eval_spec']}"]
    if loaded["kind"] == "budget":
        for field in _BUDGET_REQUIRED:
            lines.append(f"{field}={loaded[field]}")
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            f"adapter={loaded['adapter']}",
            f"train_limit={loaded['train_limit']}",
            f"heldout_limit={loaded['heldout_limit']}",
            f"stage_count={len(loaded['stages'])}",
        ]
    )
    for index, stage in enumerate(loaded["stages"]):
        lines.extend(
            [
                f"stage_{index}_method={stage['method']}",
                f"stage_{index}_data={stage['data']}",
                f"stage_{index}_steps={stage['steps']}",
                f"stage_{index}_adapter={stage['adapter']}",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--preset", required=True)
    parser.add_argument(
        "--format",
        choices=("lines", "shell", "json"),
        default="lines",
        help="lines: budget four-line protocol; shell/json: budget or stack",
    )
    args = parser.parse_args()
    try:
        loaded = load_preset(args.track, args.domain, args.preset)
    except (ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.format == "json":
        sys.stdout.write(json.dumps(loaded, sort_keys=True) + "\n")
        return
    if args.format == "shell":
        sys.stdout.write(format_shell(loaded))
        return
    if loaded["kind"] != "budget":
        parser.error(f"preset {args.preset!r} is a stack; pass --format shell or --format json")
    sys.stdout.write("\n".join(resolve_preset(args.track, args.domain, args.preset)) + "\n")


if __name__ == "__main__":
    main()
