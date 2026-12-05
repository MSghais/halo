"""The `halo launch` command line the workshop runs, in the local container and on Modal."""

from __future__ import annotations

from typing import Sequence

RUNS_REMOTE = "/runs"


def build_halo_argv(
    method: str,
    config: str,
    *,
    dry_run: bool = False,
    nproc: int = 1,
    output_dir: str | None = None,
    report_to_none: bool = False,
    max_steps: int | None = None,
    overrides: Sequence[str] = (),
) -> list[str]:
    """Return the argv for ``halo launch``; ``config`` is checkout-relative, run from the repo root."""
    cmd: list[str] = ["halo", "launch"]
    if dry_run:
        cmd.append("--dry_run")
    cmd.extend([method, config])
    if nproc > 1:
        cmd.extend(["-n", str(nproc)])
    if output_dir:
        cmd.append(f"--output_dir={output_dir}")
    if report_to_none:
        cmd.append("--report_to=none")
    if max_steps is not None and max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    for item in overrides:
        item = item.strip()
        if item:
            cmd.append(item if item.startswith("--") else f"--{item}")
    return cmd
