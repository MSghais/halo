"""Stderr progress logs for synth runs (no third-party logger dependency)."""

from __future__ import annotations

import sys
from typing import Any


def log(msg: str) -> None:
    print(f"[synth] {msg}", file=sys.stderr, flush=True)


def log_check(rid: str, sample: int, check: dict[str, Any], *, gold: str) -> None:
    detail = check.get("detail") or ""
    if check.get("ok"):
        log(f"{rid} sample={sample} KEEP final={check.get('final')!r}")
    else:
        log(f"{rid} sample={sample} DROP {detail} (gold={gold!r})")
