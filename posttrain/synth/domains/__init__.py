"""Domain packages. Each ``synth/domains/<name>/`` adds domains to the taxonomy (its
``taxonomy.yaml``: entries, aliases, ``decontam_benchmarks``, ``hub_family``/``hub_subset``) and
may export ``SEED_COMMANDS``: ``synth <command>`` subcommands whose seeds run through the general
template gate (teacher, label or numeric gold check, judge, decontamination, publish)."""

from __future__ import annotations

import argparse
import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from posttrain.synth.config import SynthConfig

SeedFetch = Callable[[argparse.Namespace, SynthConfig], tuple[list[dict[str, Any]], str]]


@dataclass(frozen=True)
class SeedCommand:
    """A ``synth <name>`` subcommand. ``fetch_seeds`` returns template seeds and a provenance note."""

    name: str
    help: str
    default_domain: str | None
    add_arguments: Callable[[argparse.ArgumentParser], None]
    fetch_seeds: SeedFetch


def seed_commands() -> dict[str, SeedCommand]:
    """Every domain package's ``SEED_COMMANDS`` by name. Raises ValueError when two packages
    claim one name."""
    found: dict[str, SeedCommand] = {}
    for info in pkgutil.iter_modules(__path__):
        if not info.ispkg:
            continue
        module = importlib.import_module(f"{__name__}.{info.name}")
        for command in getattr(module, "SEED_COMMANDS", ()):
            if command.name in found:
                raise ValueError(f"seed command {command.name!r} is defined by two domain packages")
            found[command.name] = command
    return found
