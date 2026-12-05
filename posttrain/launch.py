"""The `halo launch` command line the workshop runs, in the local container and on Modal.

Also owns a run's arm name and the Trackio copy of its YAML.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from ruamel.yaml import YAML

RUNS_REMOTE = "/runs"
_VARIANT_RE = re.compile(r"[a-z0-9][a-z0-9.-]*")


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


def resolve_arm(config_stem: str, variant: str, overrides: Sequence[str]) -> str:
    """Arm name: the config stem, plus ``__<variant>`` when launch overrides change the recipe.

    Raises ValueError when overrides come without a variant, which would file two recipes
    under one arm, or when the variant is not lowercase ``[a-z0-9.-]``.
    """
    if not variant:
        if any(item.strip() for item in overrides):
            raise ValueError(
                "overrides change the recipe, so this run is its own arm: "
                "name it with --variant (e.g. --variant lr5e-5)"
            )
        return config_stem
    if not _VARIANT_RE.fullmatch(variant):
        raise ValueError(f"--variant {variant!r}: use lowercase letters, digits, '.' and '-'")
    return f"{config_stem}__{variant}"


def write_trackio_config(config: Path, dest: Path, *, project: str, run_name: str) -> None:
    """Write ``config`` to ``dest`` with Trackio logging on, local only.

    ``report_to`` is a list field Halo takes only from YAML, hence a copy rather than a CLI
    override. Round-trips with ruamel (YAML 1.2, as Halo reads it) so other values parse
    the same; ``trackio_static_space_id: false`` keeps the callback from creating a Space.
    """
    yaml = YAML()
    data = yaml.load(config)
    data["report_to"] = "trackio"
    data["project"] = project
    data["run_name"] = run_name
    data["trackio_static_space_id"] = False
    dest.parent.mkdir(parents=True, exist_ok=True)
    yaml.dump(data, dest)
