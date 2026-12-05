#!/usr/bin/env python3
"""Print the `halo launch` argv the Modal app would run (no GPU, no Halo required).

Usage (from repo root; --track defaults to $POSTTRAIN_TRACK, else the only track):

    python posttrain/scripts/launch_halo.py \\
      --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10 --dry-run

    python posttrain/scripts/launch_halo.py --track mistral \\
      --method teacher-distill --config distill_path_check.yaml --max-steps 20

    python posttrain/scripts/launch_halo.py \\
      --method sft --config generated/ministral3-3b-base__math__sft.yaml --dry-run

The printed command runs from the repo root, in a local Halo container
(`-v $(pwd):/workspace -w /workspace`) or on Modal, where posttrain/ is mounted at
/workspace/posttrain.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from posttrain.launch import RUNS_REMOTE, build_halo_argv  # noqa: E402
from posttrain.layout import checkout_relative, load_track  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", default=None, help="track under posttrain/tracks/")
    p.add_argument("--method", default="sft", help="halo launch method (sft, teacher-distill, …)")
    p.add_argument(
        "--config",
        default="path_smoke_gemma4_lora.yaml",
        help="path under the track's configs/ (flat or generated/...), or checkout-relative",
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
        config = checkout_relative(load_track(args.track).config_path(args.config))
    except (FileNotFoundError, ValueError) as e:
        print(e, file=sys.stderr)
        return 2
    cmd = build_halo_argv(
        args.method,
        config,
        dry_run=args.dry_run,
        nproc=args.nproc,
        output_dir=f"{RUNS_REMOTE}/{args.run_id}/output",
        report_to_none=args.report_to_none,
        max_steps=args.max_steps,
        overrides=args.overrides,
    )
    print("# local preview of Modal/Halo argv (run from the repo root) — does not execute")
    print(" ".join(shlex.quote(c) for c in cmd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
