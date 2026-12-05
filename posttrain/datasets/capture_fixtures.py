#!/usr/bin/env python3
"""Stream real Hub rows into datasets/fixtures/ (parquet + meta.json with Hub revision).

No hand-written rows (CLAUDE.md §1). Re-run when Hub schemas change.

    
    uv sync --group local
    uv run --group local python datasets/capture_fixtures.py
    uv run --group local python datasets/capture_fixtures.py --entry chat_ultrachat -n 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    print("PyYAML required", file=sys.stderr)
    raise SystemExit(2) from None

DATASETS_DIR = Path(__file__).resolve().parent
CATALOG_PATH = DATASETS_DIR / "catalog.yaml"
FIXTURES_DIR = DATASETS_DIR / "fixtures"

# Plan names UltraChat, Tulu-3, OpenR1, GSM8K — capture train and GSM8K test.
DEFAULT_ENTRIES = (
    "chat_ultrachat",
    "instruct_tulu3",
    "math_openr1",
    "math_gsm8k_train",
    "math_gsm8k_test",
)


def load_catalog() -> dict:
    return yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))


def entry_by_id(catalog: dict, entry_id: str) -> dict:
    hit = next((e for e in catalog.get("entries") or [] if e.get("id") == entry_id), None)
    if hit is None:
        raise KeyError(entry_id)
    return hit


def hub_spec(entry: dict) -> tuple[str, str | None, str]:
    train = entry.get("train")
    if train and train.get("hf_path"):
        return train["hf_path"], train.get("subset"), train.get("split") or "train"
    for ev in entry.get("eval") or []:
        if ev.get("hf_path"):
            return ev["hf_path"], ev.get("subset"), ev.get("split") or "test"
    raise ValueError(f"entry {entry.get('id')} has no Hub path")


def capture_one(entry_id: str, *, n: int) -> Path:
    from datasets import load_dataset
    import pyarrow as pa
    import pyarrow.parquet as pq

    catalog = load_catalog()
    entry = entry_by_id(catalog, entry_id)
    hf_path, subset, split = hub_spec(entry)

    kwargs: dict[str, Any] = {"path": hf_path, "split": split, "streaming": True}
    if subset:
        kwargs["name"] = subset
    ds = load_dataset(**kwargs)

    rows: list[dict] = []
    for i, row in enumerate(ds):
        if i >= n:
            break
        # Drop non-JSON-serializable nested oddities carefully — keep Hub shape.
        clean = {}
        for k, v in dict(row).items():
            clean[k] = v
        rows.append(clean)

    if not rows:
        raise RuntimeError(f"streamed 0 rows from {hf_path}@{split}")

    # Prefer Hub commit SHA; fall back to datasets info version/hash.
    revision = None
    try:
        from huggingface_hub import dataset_info

        di = dataset_info(hf_path)
        revision = getattr(di, "sha", None)
    except Exception:  # noqa: BLE001
        pass
    if not revision:
        info = getattr(ds, "info", None)
        if info is not None:
            revision = getattr(info, "version", None) or getattr(info, "hash", None)
            if revision is not None:
                revision = str(revision)

    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIXTURES_DIR / f"{entry_id}.parquet"
    # Normalize values for Arrow — stringify unsupported nested types as JSON.
    normalized = []
    for row in rows:
        nr = {}
        for k, v in row.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                nr[k] = v
            elif isinstance(v, list):
                nr[k] = v
            else:
                nr[k] = json.loads(json.dumps(v, default=str))
        normalized.append(nr)
    table = pa.Table.from_pylist(normalized)
    pq.write_table(table, out)

    meta = {
        "entry_id": entry_id,
        "hf_path": hf_path,
        "subset": subset,
        "split": split,
        "n": len(rows),
        "revision": revision,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "columns": list(normalized[0].keys()),
        "parquet": out.name,
    }
    meta_path = FIXTURES_DIR / f"{entry_id}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, sort_keys=True))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--entry", action="append", dest="entries", help="catalog entry id (repeatable)")
    p.add_argument("-n", type=int, default=20, help="rows per source (default 20)")
    args = p.parse_args(argv)
    entries = args.entries or list(DEFAULT_ENTRIES)
    failed = 0
    for eid in entries:
        try:
            capture_one(eid, n=args.n)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {eid}: {exc}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    code = main()
    # datasets/pyarrow can abort during interpreter finalization (GIL release).
    # Hard-exit after successful writes so the fixtures stay usable.
    os._exit(code)
