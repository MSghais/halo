#!/usr/bin/env python3
"""Print the `halo launch` argv the Modal app would run (no GPU, no Halo required).

Usage (from repo root):

    python scripts/launch_halo.py \\
      --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10 --dry-run

    python scripts/launch_halo.py \\
      --method teacher-distill --config distill_path_check.yaml --max-steps 20

    python scripts/launch_halo.py \\
      --method sft --config generated/ministral3-3b-base__math__sft.yaml --dry-run
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"  # workshop/configs
# Paths as seen inside the Halo/Modal container (see modal/halo_app.py).
CONFIGS_REMOTE = "/configs"
RUNS_REMOTE = "/runs"


def resolve_config_rel(config: str) -> str:
    """Return path relative to configs/ (posix). Flat names stay basename-only."""
    raw = Path(config)
    if raw.suffix not in {".yaml", ".yml"}:
        raw = raw.with_suffix(".yaml")
    # Absolute or already under CONFIGS_DIR.
    if raw.is_absolute():
        try:
            return raw.resolve().relative_to(CONFIGS_DIR.resolve()).as_posix()
        except ValueError as e:
            raise FileNotFoundError(f"config outside configs/: {raw}") from e
    # Nested (e.g. generated/foo.yaml) or flat (foo.yaml).
    candidate = (CONFIGS_DIR / raw).resolve()
    if candidate.is_file():
        return candidate.relative_to(CONFIGS_DIR.resolve()).as_posix()
    # Basename-only fallback for flat configs.
    flat = CONFIGS_DIR / raw.name
    if flat.is_file():
        return flat.name
    raise FileNotFoundError(f"missing config: {CONFIGS_DIR / raw}")


def build_argv(
    method: str,
    config: str,
    *,
    dry_run: bool,
    nproc: int,
    max_steps: int | None,
    report_to_none: bool,
    run_id: str,
    overrides: list[str],
) -> list[str]:
    rel = resolve_config_rel(config)
    local = CONFIGS_DIR / rel
    if not local.is_file():
        raise FileNotFoundError(f"missing config: {local}")

    cmd: list[str] = ["halo", "launch"]
    if dry_run:
        cmd.append("--dry_run")
    cmd.append(method)
    cmd.append(f"{CONFIGS_REMOTE}/{rel}")
    if nproc > 1:
        cmd.extend(["-n", str(nproc)])
    cmd.append(f"--output_dir={RUNS_REMOTE}/{run_id}/output")
    if report_to_none:
        cmd.append("--report_to=none")
    if max_steps is not None and max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    for item in overrides:
        item = item.strip()
        if not item:
            continue
        cmd.append(item if item.startswith("--") else f"--{item}")
    return cmd


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", default="sft", help="halo launch method (sft, teacher-distill, …)")
    p.add_argument(
        "--config",
        default="path_smoke_gemma4_lora.yaml",
        help="path under configs/ (flat or generated/...)",
    )
    p.add_argument("--nproc", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--dry-run", action="store_true", help="include halo --dry_run")
    p.add_argument(
        "--report-to-none",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="append --report_to=none (default: leave YAML report_to alone)",
    )
    p.add_argument(
        "--run-id",
        default="local_preview",
        help="placeholder run id for --output_dir",
    )
    p.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="extra Halo field overrides (learning_rate=1e-5 or --learning_rate=1e-5)",
    )
    args = p.parse_args(argv)

    try:
        cmd = build_argv(
            args.method,
            args.config,
            dry_run=args.dry_run,
            nproc=args.nproc,
            max_steps=args.max_steps,
            report_to_none=args.report_to_none,
            run_id=args.run_id,
            overrides=list(args.overrides),
        )
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2

    print("# local preview of Modal/Halo argv — does not execute")
    print(" ".join(shlex.quote(c) for c in cmd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
