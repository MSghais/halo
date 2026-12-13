"""Merge a local synth run into an existing Hub dataset (append + dedupe)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from posttrain.synth.check import strip_eq_markup
from posttrain.synth.export import write_jsonl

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
    """Attempt key: question (or prompt_hash) + sample index; a fan-out attempt is keyed by its
    teacher and per-teacher sample instead, so a re-run with new teachers appends."""
    q = (row.get("question") or "").strip()
    if not q:
        q = str(row.get("prompt_hash") or row.get("id") or "")
    teacher = row.get("teacher")
    if teacher:
        return f"{_fp(q)}::{teacher}::{int(row.get('teacher_sample') or 0)}"
    sample = int(row.get("sample") or 0)
    return f"{_fp(q)}::{sample}"


def question_key(row: Mapping[str, Any]) -> str:
    """Content key used to share one remapped id across train and sidecar rows."""
    q = (row.get("question") or "").strip()
    if q:
        return _fp(q)
    return user_fingerprint(row)


def _fp(text: str) -> str:
    normalized = " ".join(strip_eq_markup(text).split())
    return hashlib.sha256(normalized.encode()).hexdigest()[:24]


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
    id_map: dict[str, str] | None = None,
    used_ids: set[str] | None = None,
    content_to_id: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    """Keep existing rows, append new fingerprints; optionally remapping colliding ids.

    When ``content_to_id`` is provided, rows that share ``question_key`` reuse the same
    remapped id (train + sidecar stay aligned).

    Returns ``(merged, stats, id_map)``.
    """
    merged: list[dict[str, Any]] = [dict(r) for r in existing]
    seen = {fingerprint(r) for r in merged}
    used = used_ids if used_ids is not None else {str(r.get("id") or "") for r in merged if r.get("id")}
    id_map = id_map if id_map is not None else {}
    content_to_id = content_to_id if content_to_id is not None else {}
    for r in merged:
        ck = question_key(r)
        rid = str(r.get("id") or "")
        if ck and rid and ck not in content_to_id:
            content_to_id[ck] = rid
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
        ck = question_key(row)
        if remap_ids and rid:
            if ck and ck in content_to_id:
                row["id"] = content_to_id[ck]
            elif rid in id_map:
                row["id"] = id_map[rid]
            elif rid in used:
                new_id = _next_id(used, rid)
                id_map[rid] = new_id
                remapped += 1
                row["id"] = new_id
            used.add(str(row["id"]))
            if ck:
                content_to_id.setdefault(ck, str(row["id"]))
        seen.add(fp)
        merged.append(row)
        appended += 1
    return (
        merged,
        {
            "kept_existing": len(existing),
            "appended": appended,
            "skipped_dupes": skipped,
            "remapped_ids": remapped,
        },
        id_map,
    )


def merge_train_and_sidecar(
    *,
    existing_train: Sequence[Mapping[str, Any]],
    existing_sidecar: Sequence[Mapping[str, Any]],
    new_train: Sequence[Mapping[str, Any]],
    new_sidecar: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Append-dedupe train by user text and sidecar by ``sidecar_fingerprint`` with a shared id map."""
    used_ids = {
        str(r.get("id") or "")
        for r in list(existing_train) + list(existing_sidecar)
        if r.get("id")
    }
    content_to_id: dict[str, str] = {}
    for r in list(existing_train) + list(existing_sidecar):
        ck = question_key(r)
        rid = str(r.get("id") or "")
        if ck and rid and ck not in content_to_id:
            content_to_id[ck] = rid
    id_map: dict[str, str] = {}
    train, train_stats, id_map = merge_rows_by_fingerprint(
        existing_train,
        new_train,
        fingerprint=user_fingerprint,
        remap_ids=True,
        id_map=id_map,
        used_ids=used_ids,
        content_to_id=content_to_id,
    )
    side, side_stats, id_map = merge_rows_by_fingerprint(
        existing_sidecar,
        new_sidecar,
        fingerprint=sidecar_fingerprint,
        remap_ids=True,
        id_map=id_map,
        used_ids=used_ids,
        content_to_id=content_to_id,
    )
    return {
        "train": train,
        "sidecar": side,
        "train_stats": train_stats,
        "sidecar_stats": side_stats,
        "id_map": id_map,
    }


def write_merged_domain(
    out_dir: Path | str,
    *,
    train: Sequence[Mapping[str, Any]],
    sidecar: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    out = Path(out_dir)
    n_train = write_jsonl(out / "train.jsonl", train)
    n_side = write_jsonl(out / "sidecar.jsonl", sidecar)
    return {"train": n_train, "sidecar": n_side}
