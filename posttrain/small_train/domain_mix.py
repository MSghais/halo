"""Build and reload frozen train/held-out mixtures for local domain experiments."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import data as catalog_data


def resolve_sources(domains: list[str], *, halo_only: bool = False) -> list[catalog_data.Source]:
    """Resolve every selected domain, refusing skipped or empty sources."""
    sources = {}
    for domain in domains:
        found, skipped = catalog_data.domain_sources(domain, halo_only=halo_only)
        if skipped or not found:
            raise ValueError(f"{domain}: cannot build the requested mix: {skipped or 'no train sources'}")
        for source in found:
            sources.setdefault(source.entry_id, source)
    if not sources:
        raise ValueError("select at least one domain")
    return list(sources.values())


def prompt_key(row: dict) -> str:
    """Normalize the input turns so repeated prompts cannot cross the split."""
    turns = [(turn["role"], " ".join(turn["content"].casefold().split()))
             for turn in row["messages"] if turn["role"] != "assistant"]
    if not turns:
        raise ValueError("a mixture row needs an input turn")
    return json.dumps(turns, ensure_ascii=False)


def manifest(directory: Path | str) -> dict:
    """Read the selection and file hashes of a saved mixture."""
    path = Path(directory) / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != 1:
        raise ValueError(f"unsupported mixture manifest: {path}")
    return value


def load(directory: Path | str) -> tuple[list[dict], list[dict], dict]:
    """Reload the exact saved split, verifying hashes, counts and prompt isolation."""
    directory = Path(directory)
    meta = manifest(directory)
    splits = {}
    for split in ("train", "eval"):
        payload = (directory / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(payload).hexdigest() != meta["sha256"][split]:
            raise ValueError(f"{split}.jsonl differs from its manifest; rebuild the mixture")
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
        counts = dict(Counter(row["source"] for row in rows))
        if counts != meta["counts"][split]:
            raise ValueError(f"{split}: source counts differ from the mixture manifest")
        splits[split] = rows
    keys = [prompt_key(row) for split in splits.values() for row in split]
    if len(set(keys)) != len(keys):
        raise ValueError("saved mixture contains repeated prompts")
    return splits["train"], splits["eval"], meta


def build(
    domains: list[str], sources: list[catalog_data.Source], directory: Path | str,
    n_train: int, n_eval: int, *, seed: int = 0,
    limits: catalog_data.DataLimits | None = None, progress: bool = False,
) -> dict:
    """Save equal example budgets per source; stop if any source fails or loses a split.

    Zero requests full data. Exact repeated inputs are removed, with eval taking priority.
    """
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"mixture directory is not empty: {directory}; use --dataset-dir to reuse it")
    count = len(sources)
    if not count or any(limit < 0 or 0 < limit < count for limit in (n_train, n_eval)):
        raise ValueError("each bounded split must have at least one row per selected source")
    train, evals, stats = [], [], []
    source_domains = {}
    catalog = catalog_data.load_catalog().get("domains") or {}
    for domain in domains:
        for ref in catalog[domain].get("train_sources") or []:
            source_domains.setdefault(ref["ref"], domain)
    for index, source in enumerate(sources):
        train_budget = n_train // count + (index < n_train % count) if n_train else 0
        eval_budget = n_eval // count + (index < n_eval % count) if n_eval else 0
        tr, ev, stat = catalog_data.load_rows(
            source, train_budget, eval_budget, seed=seed + index, limits=limits, progress=progress,
        )
        for row in tr + ev:
            row["source"] = source.entry_id
            row["domain"] = source_domains[source.entry_id]
        train.extend(tr)
        evals.extend(ev)
        stats.append(stat)
    seen = set()
    cleaned = {}
    removed = {}
    for name, rows in (("eval", evals), ("train", train)):
        kept = []
        for row in rows:
            key = prompt_key(row)
            if key not in seen:
                seen.add(key)
                kept.append(row)
        cleaned[name] = kept
        removed[name] = len(rows) - len(kept)
        present = {row["source"] for row in kept}
        missing = {source.entry_id for source in sources} - present
        if missing:
            raise ValueError(f"{name}: sources have no unique rows: {sorted(missing)}; request more data")
        random.Random(seed).shuffle(kept)
    counts = {name: dict(Counter(row["source"] for row in rows)) for name, rows in cleaned.items()}
    for stat, source in zip(stats, sources, strict=True):
        stat.update(train=counts["train"][source.entry_id], eval=counts["eval"][source.entry_id])
    meta = {
        "schema": 1, "domains": domains, "sources": [asdict(source) for source in sources],
        "seed": seed, "requested": {"train": n_train, "eval": n_eval},
        "balance": "equal examples per unique source before deduplication",
        "split_policy": "seeded source rows; exact input deduplication; eval takes priority",
        "counts": counts, "duplicates_removed": removed, "per_source": stats, "sha256": {},
    }
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in cleaned.items():
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        (directory / f"{name}.jsonl").write_bytes(payload)
        meta["sha256"][name] = hashlib.sha256(payload).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
