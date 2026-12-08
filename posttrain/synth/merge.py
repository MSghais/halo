"""Merge a local synth run into an existing Hub dataset (append + dedupe)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from posttrain.synth.export import read_jsonl, write_jsonl
from posttrain.synth.log import log

_ID_TAIL_RE = re.compile(r"^(?P<prefix>.*?)(?P<num>\d+)$")


def user_fingerprint(row: Mapping[str, Any]) -> str:
    """Stable key for an SFT / prompt row: user text, else question, else whole id."""
    messages = row.get("messages")
    if isinstance(messages, list):
        for turn in messages:
            if isinstance(turn, dict) and turn.get("role") == "user":
                return _fp(str(turn.get("content") or ""))
    prompt = row.get("prompt")
    if isinstance(prompt, list):
        for turn in prompt:
            if isinstance(turn, dict) and turn.get("role") == "user":
                return _fp(str(turn.get("content") or ""))
    question = row.get("question")
    if question:
        return _fp(str(question))
    return _fp(str(row.get("id") or ""))


def sidecar_fingerprint(row: Mapping[str, Any]) -> str:
    """Attempt key: question (or prompt_hash) + sample index."""
    q = (row.get("question") or "").strip()
    if not q:
        q = str(row.get("prompt_hash") or row.get("id") or "")
    sample = int(row.get("sample") or 0)
    return f"{_fp(q)}::{sample}"


def _fp(text: str) -> str:
    return hashlib.sha256(text.strip().encode()).hexdigest()[:24]


def _next_id(used: set[str], preferred: str) -> str:
    if preferred and preferred not in used:
        return preferred
    match = _ID_TAIL_RE.match(preferred or "row-0")
    if match:
        prefix = match.group("prefix")
        width = len(match.group("num"))
        n = int(match.group("num"))
    else:
        prefix = (preferred or "row") + "-"
        width = 5
        n = 0
    while True:
        n += 1
        candidate = f"{prefix}{n:0{width}d}"
        if candidate not in used:
            return candidate


def merge_rows_by_fingerprint(
    existing: Sequence[Mapping[str, Any]],
    new_rows: Sequence[Mapping[str, Any]],
    *,
    fingerprint,
    remap_ids: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep existing rows, append new fingerprints; optionally remapping colliding ids.

    Returns ``(merged, stats)`` where stats has ``kept_existing``, ``appended``, ``skipped_dupes``,
    ``remapped_ids``.
    """
    merged: list[dict[str, Any]] = [dict(r) for r in existing]
    seen = {fingerprint(r) for r in merged}
    used_ids = {str(r.get("id") or "") for r in merged if r.get("id")}
    # Map old new-id → remapped id when the same local id means a different fingerprint.
    id_map: dict[str, str] = {}
    appended = 0
    skipped = 0
    remapped = 0
    for raw in new_rows:
        row = dict(raw)
        fp = fingerprint(row)
        if fp in seen:
            skipped += 1
            continue
        rid = str(row.get("id") or "")
        if remap_ids and rid:
            # Same preferred id already used for a different fingerprint → new id.
            if rid in used_ids and rid not in id_map:
                # Only remap if this id is already bound to a different content.
                existing_same_id = next((r for r in merged if str(r.get("id")) == rid), None)
                if existing_same_id is not None and fingerprint(existing_same_id) != fp:
                    new_id = _next_id(used_ids, rid)
                    id_map[rid] = new_id
                    remapped += 1
            if rid in id_map:
                row["id"] = id_map[rid]
            elif rid in used_ids:
                # Id taken by identical fingerprint already handled by seen; otherwise allocate.
                new_id = _next_id(used_ids, rid)
                row["id"] = new_id
                id_map[rid] = new_id
                remapped += 1
            used_ids.add(str(row["id"]))
        seen.add(fp)
        merged.append(row)
        appended += 1
    return merged, {
        "kept_existing": len(existing),
        "appended": appended,
        "skipped_dupes": skipped,
        "remapped_ids": remapped,
    }


def merge_train_and_sidecar(
    *,
    existing_train: Sequence[Mapping[str, Any]],
    existing_sidecar: Sequence[Mapping[str, Any]],
    new_train: Sequence[Mapping[str, Any]],
    new_sidecar: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Append-dedupe train by user text and sidecar by question+sample."""
    train, train_stats = merge_rows_by_fingerprint(
        existing_train, new_train, fingerprint=user_fingerprint, remap_ids=True
    )
    # Sidecar: first build id remaps from train merge so attempts follow train ids when possible.
    # Fingerprint-dedupe is enough; remap colliding ids the same way.
    side, side_stats = merge_rows_by_fingerprint(
        existing_sidecar, new_sidecar, fingerprint=sidecar_fingerprint, remap_ids=True
    )
    return {
        "train": train,
        "sidecar": side,
        "train_stats": train_stats,
        "sidecar_stats": side_stats,
    }


def write_merged_domain(
    out_dir,
    *,
    train: Sequence[Mapping[str, Any]],
    sidecar: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    from pathlib import Path

    out = Path(out_dir)
    n_train = write_jsonl(out / "train.jsonl", train)
    n_side = write_jsonl(out / "sidecar.jsonl", sidecar)
    return {"train": n_train, "sidecar": n_side}
