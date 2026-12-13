#!/usr/bin/env python3
"""Catalog → chat `messages` rows for small-model dataset tests.

Resolves a catalog **domain** (``datasets/catalogs/`` ``domains:``) or explicit **entry
ids** (active catalog entries or ``datasets/candidates/*.yaml`` inventories) into
``{"messages": [...]}`` rows: train slice + held-out slice from the same stream.

Unlike Halo, sources with ``include_in_halo: false`` are used too, as long as a row
converter exists (messages / chat / alpaca / prompt+response). That is the point: test a
dataset on a small model *before* converting it for Halo.

Eval benchmarks (``train_policy: never``) are never loaded as train rows.

CPU preview (needs ``uv sync --group local``)::

    uv run --group local python small_train/data.py list
    uv run --group local python small_train/data.py list --domain math
    uv run --group local python small_train/data.py preview --domain math -n 2
    uv run --group local python small_train/data.py preview --sources math_metamath,math_gsm8k_train -n 2
    uv run --group local python small_train/data.py tasks --domain finance
    uv run --group local python small_train/data.py overlap --domain math -n 5000
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import itertools
import json
import re
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

# Layout is identical locally and inside the Modal image (/workspace/posttrain/...).
ROOT = Path(__file__).resolve().parent.parent
CHECKOUT_ROOT = ROOT.parent
DATASETS_DIR = ROOT / "datasets"
INVENTORY_DIR = DATASETS_DIR / "candidates"
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

from catalog_lib import (  # noqa: E402
    domain_eval_benchmarks,
    lm_eval_tasks,
    load_benchmarks,
    load_catalog as _load_active_catalog,
)
from contamination import BenchmarkIndex, item_text, overlap_report  # noqa: E402

# (prompt column, response column) pairs tried in order for format: prompt rows.
PROMPT_PAIRS = (
    ("query", "response"),
    ("question", "answer"),
    ("problem", "solution"),
    ("instruction", "output"),
    ("instruction", "response"),
    ("prompt", "response"),
    ("prompt", "completion"),
    ("input", "output"),
    ("input", "response"),
)
MESSAGE_FIELDS = ("messages", "conversations", "conversation", "chat")
UNSUPPORTED_FORMATS = {"preference", "preference_pairs", "hh_rlhf", "text"}


# ---------------------------------------------------------------- logging

_T0 = None


def log(msg: str) -> None:
    """Timestamped progress line (elapsed since the first call), flushed immediately."""
    import time

    global _T0
    if _T0 is None:
        _T0 = time.time()
    el = int(time.time() - _T0)
    print(f"[{el // 60:02d}:{el % 60:02d}] {msg}", flush=True)


# ---------------------------------------------------------------- catalog


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_catalog() -> dict:
    """Active merged catalog from ``datasets/catalogs/``."""
    return _load_active_catalog()


def all_entries() -> dict[str, dict]:
    """Entry id → entry, active catalog first, then candidates/*.yaml inventories."""
    out: dict[str, dict] = {}
    for e in load_catalog().get("entries") or []:
        if e.get("id"):
            out[e["id"]] = e
    if INVENTORY_DIR.is_dir():
        for path in sorted(INVENTORY_DIR.glob("*.yaml")):
            if path.name == "index.yaml":
                continue
            for e in _load_yaml(path).get("entries") or []:
                if e.get("id") and e["id"] not in out:
                    out[e["id"]] = {**e, "_inventory": path.name}
    return out


def _convert_module():
    """Load datasets/convert.py by path (a `datasets` package import would shadow HF datasets)."""
    spec = importlib.util.spec_from_file_location("halo_convert", DATASETS_DIR / "convert.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- sources


@dataclass
class Source:
    """One loadable train source, resolved from a catalog entry."""

    entry_id: str
    hf_path: str
    split: str = "train"
    subset: str | None = None
    format: str = "messages"
    conversation_field: str | None = None
    columns: dict = field(default_factory=dict)
    convert_spec: dict = field(default_factory=dict)
    # Catalog train.filter, e.g. {column: category, equals: Physics}. Rows that miss it
    # are skipped, so a shared Hub set can feed several domain sources.
    row_filter: dict | None = None
    note: str = ""
    revision: str | None = None

    def describe(self) -> str:
        sub = f" [{self.subset}]" if self.subset else ""
        return f"{self.entry_id}: {self.hf_path}{sub}@{self.split} ({self.format})"


def _strip_slice(split: str) -> str:
    """'train[:5000]' → 'train' (we take our own slice from the stream)."""
    return re.sub(r"\[.*\]$", "", split or "train") or "train"


def source_from_entry(entry: dict) -> Source:
    """Build a Source, or raise ValueError with the reason it cannot be trained on."""
    eid = entry.get("id", "?")
    train = entry.get("train") or {}
    if not train.get("hf_path"):
        raise ValueError(f"{eid}: no train.hf_path (eval-only entry)")
    if train.get("train_policy") == "never":
        raise ValueError(f"{eid}: train_policy never")
    lab = ((entry.get("lab_configurations") or [{}])[0] or {}).get("settings") or {}
    fmt = (train.get("format") or lab.get("format") or "").lower()
    if lab.get("text_column") and not fmt:
        fmt = "text"
    if fmt in UNSUPPORTED_FORMATS:
        raise ValueError(f"{eid}: format {fmt!r} is not SFT chat data")
    filt = train.get("filter") or {}
    row_filter = None
    if isinstance(filt, dict) and filt.get("column"):
        row_filter = {"column": str(filt["column"]), "equals": filt.get("equals")}
    return Source(
        entry_id=eid,
        hf_path=train["hf_path"],
        split=_strip_slice(train.get("split") or lab.get("dataset_split") or "train"),
        subset=train.get("subset") or lab.get("dataset_config"),
        format=fmt or "auto",
        conversation_field=train.get("conversation_field"),
        columns=dict(lab.get("columns") or train.get("columns") or {}),
        convert_spec=dict(train.get("convert") or {}),
        row_filter=row_filter,
        revision=train.get("revision") or entry.get("revision"),
    )


def domain_sources(domain: str, *, halo_only: bool = False) -> tuple[list[Source], list[str]]:
    """Train sources for a catalogs/ domain mix. Returns (sources, skipped-reasons)."""
    catalog = load_catalog()
    domains = catalog.get("domains") or {}
    if domain not in domains:
        raise SystemExit(
            f"domain {domain!r} has no mix in datasets/catalogs/ "
            f"(have: {', '.join(sorted(domains))}). "
            f"Use --sources <entry ids> for inventory candidates (data.py list --domain {domain})."
        )
    entries = all_entries()
    sources: list[Source] = []
    skipped: list[str] = []
    for ref in domains[domain].get("train_sources") or []:
        rid = ref.get("ref")
        if halo_only and not ref.get("include_in_halo", True):
            skipped.append(f"{rid}: include_in_halo false (--halo-only)")
            continue
        entry = entries.get(rid)
        if entry is None:
            skipped.append(f"{rid}: not found in catalog")
            continue
        try:
            sources.append(source_from_entry(entry))
        except ValueError as exc:
            skipped.append(str(exc))
    return sources, skipped


def sources_by_ids(ids: list[str]) -> list[Source]:
    entries = all_entries()
    out = []
    for eid in ids:
        if eid not in entries:
            raise SystemExit(f"unknown entry id {eid!r} (data.py list shows ids)")
        out.append(source_from_entry(entries[eid]))
    return out


# ---------------------------------------------------------------- row conversion


def _norm_messages(raw: Any) -> list[dict] | None:
    if not isinstance(raw, list) or not raw:
        return None
    role_map = {"human": "user", "gpt": "assistant", "model": "assistant", "bot": "assistant"}
    out = []
    for m in raw:
        if not isinstance(m, dict):
            return None
        role = m.get("role") or m.get("from")
        content = m.get("content", m.get("value"))
        if not isinstance(content, str) or not role:
            return None
        role = role_map.get(role, role)
        if role == "system" and not content.strip():
            continue
        out.append({"role": role, "content": content})
    return out


def make_converter(src: Source) -> Callable[[dict], dict | None]:
    conv = _convert_module()
    known = (conv.converter_from_spec(src.convert_spec) if src.convert_spec
             else conv.CONVERTERS.get(src.entry_id))

    def _passes_filter(row: dict) -> bool:
        filt = src.row_filter
        if not filt:
            return True
        return row.get(filt["column"]) == filt["equals"]

    def to_messages(row: dict) -> dict | None:
        if not _passes_filter(row):
            return None
        msgs = None
        if known is not None:
            msgs = known(row).get("messages")
        else:
            # Rows win over the declared format: catalog `prompt` sources sometimes
            # ship a messages column (e.g. finance_nemotron).
            fields = [src.conversation_field, *MESSAGE_FIELDS]
            for f in fields:
                if f and f in row:
                    msgs = _norm_messages(row[f])
                    break
        if msgs is None and src.format in ("alpaca", "auto") and "instruction" in row:
            msgs = conv.alpaca_to_messages(row)["messages"]
        if msgs is None and src.format in (
            "prompt", "auto", "chat", "question_answer", "input_output",
        ):
            if {"prompt", "response"} <= set(src.columns):
                pairs = [(src.columns["prompt"], src.columns["response"])]
            elif src.format == "input_output":
                pairs = (("input", "output"), *PROMPT_PAIRS)
            elif src.format == "question_answer":
                pairs = (("question", "answer"), *PROMPT_PAIRS)
            else:
                pairs = PROMPT_PAIRS
            for p, r in pairs:
                if isinstance(row.get(p), str) and isinstance(row.get(r), str):
                    msgs = [
                        {"role": "user", "content": row[p].strip()},
                        {"role": "assistant", "content": row[r].strip()},
                    ]
                    break
        if not msgs or not any(m["role"] == "assistant" and m["content"].strip() for m in msgs):
            return None
        return {"messages": msgs}

    return to_messages


DATA_MODES = ("auto", "stream", "download")
DATA_EXTS = (".parquet", ".jsonl", ".json", ".jsonl.gz", ".json.gz", ".csv", ".arrow")
OTHER_SPLITS = ("test", "validation", "valid", "val", "dev", "eval")
SLICE_VERSION = 2  # bump when row conversion changes, to invalidate saved slices


@dataclass
class DataLimits:
    """How a source may be read. See README "Data loading"."""

    mode: str = "auto"  # auto: local snapshot → saved slice → Hub stream; stream: skip local
    shuffle_buffer: int = 5000  # upper bound; actual = min(this, 4 × rows needed); 0 = first rows
    stream_timeout: float = 120.0  # seconds per source when streaming from the Hub; 0 = none
    max_shards: int = 1  # download mode: data files fetched per source; 0 = all
    refresh: bool = False  # ignore saved slices
    min_free_gb: float = 2.0  # download mode refuses to leave less free disk than this


def hf_home() -> Path:
    import os

    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")


def hub_cache() -> Path:
    import os

    return Path(os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
                or hf_home() / "hub")


def slices_dir() -> Path:
    return hf_home() / "small_train_slices"


def split_files(files: list[str], subset: str | None, split: str) -> list[str]:
    """Pick the data files of one (subset, split) from a repo file list (Hub layouts:
    data/train-0000x.parquet, <subset>/train-*.parquet, single MetaMathQA-395K.json …)."""
    cands = [f for f in files if f.endswith(DATA_EXTS) and not f.split("/")[-1].startswith(".")]

    def split_of(f: str) -> str | None:
        parts = f.split("/")
        for sp in (split, *OTHER_SPLITS, "train"):
            if sp in parts[:-1] or re.match(rf"{re.escape(sp)}([-_.]|$)", parts[-1]):
                return sp
        return None

    sel = [f for f in cands if split_of(f) == split]
    if not sel and split == "train":
        # Single-file datasets with no split in the name (MetaMathQA-395K.json).
        sel = [f for f in cands if split_of(f) is None]
    if subset and subset != "default":
        sel = [f for f in sel if subset in f.split("/")[:-1]]
    else:
        # Repos with several configs (OpenR1: data/ + extended/): prefer the default one.
        dflt = [f for f in sel if f.split("/")[0] in ("data", "default")]
        sel = dflt or sel
    return sorted(sel)


def local_files(src: Source) -> list[Path]:
    """Data files for src already in the Hugging Face hub cache. Filesystem only."""
    repo = hub_cache() / f"datasets--{src.hf_path.replace('/', '--')}" / "snapshots"
    if not repo.is_dir():
        return []
    best: list[Path] = []
    snapshots = [repo / src.revision] if src.revision else repo.iterdir()
    for snap in snapshots:
        if not snap.is_dir():
            continue
        files = [str(p.relative_to(snap)) for p in snap.rglob("*") if p.is_file() or p.is_symlink()]
        picked = [snap / f for f in split_files(files, src.subset, src.split)]
        picked = [p for p in picked if p.exists()]  # broken symlink = blob never downloaded
        if len(picked) > len(best):
            best = picked
    return best


def _builder(path: str) -> str:
    for ext, name in ((".parquet", "parquet"), (".csv", "csv"), (".arrow", "arrow")):
        if path.endswith(ext):
            return name
    return "json"


_OFFLINE_ENV = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")


def dataset_cache_bytes(hf_path: str) -> int:
    """Bytes of a dataset repo already in the hub cache (0 when nothing is stored)."""
    if not hf_path:
        return 0
    blobs = hub_cache() / f"datasets--{hf_path.replace('/', '--')}" / "blobs"
    if not blobs.is_dir():
        return 0
    return sum(p.stat().st_size for p in blobs.iterdir() if p.is_file())


def format_mb(n_bytes: int) -> str:
    return f"{n_bytes / 2**20:.1f} MB"


def describe_dataset(spec: dict) -> str:
    """``org/name [subset] split=...`` from a benchmark or catalog row. Empty when it names no Hub set."""
    path = spec.get("hf_dataset") or spec.get("hf_path") or ""
    if not path:
        return ""
    parts = [str(path)]
    subset = spec.get("config") or spec.get("subset")
    if subset:
        parts.append(f"[{subset}]")
    if spec.get("split"):
        parts.append(f"split={spec['split']}")
    return " ".join(parts)


def load_logged_dataset(name: str, hf_path: str, subset: str | None, split: str) -> int:
    """Read one Hub split, downloading it when it is not cached, and log size and time.

    Returns the number of rows. The caller keeps going when this raises: one dataset
    must not stop the others.
    """
    import time

    from datasets import load_dataset

    cached = dataset_cache_bytes(hf_path)
    label = describe_dataset({"hf_path": hf_path, "subset": subset, "split": split})
    state = f"cache {format_mb(cached)}" if cached else "not cached, downloading"
    log(f"[data] {name}: {label} — {state}")
    started = time.time()
    with allow_hub_download():
        ds = load_dataset(hf_path, subset, split=_strip_slice(split))
    n_rows = len(ds)
    del ds
    gc.collect()
    log(f"[data] {name}: {n_rows} rows in {time.time() - started:.1f}s, "
        f"cache {format_mb(dataset_cache_bytes(hf_path))}")
    return n_rows


def _hub_offline() -> bool:
    import os

    return any(os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"} for name in _OFFLINE_ENV)


def _env_offline(saved: dict[str, str | None]) -> bool:
    return any((value or "").strip().lower() in {"1", "true", "yes", "on"} for value in saved.values())


@contextmanager
def allow_hub_download():
    """Reach the Hub for this block, then restore the caller's offline flags.

    ``huggingface_hub`` copies ``HF_HUB_OFFLINE`` into a constant at import, so clearing
    the environment variable alone does not reopen the Hub.
    """
    import os
    import sys

    saved_env = {name: os.environ.get(name) for name in _OFFLINE_ENV}
    for name in _OFFLINE_ENV:
        os.environ[name] = "0"
    touched: list[tuple[Any, str, Any]] = []

    def _open(module: Any, names: tuple[str, ...]) -> None:
        for attr in names:
            if hasattr(module, attr):
                touched.append((module, attr, getattr(module, attr)))
                setattr(module, attr, False)

    hub = sys.modules.get("huggingface_hub.constants")
    if hub is not None:
        _open(hub, ("HF_HUB_OFFLINE",))
    datasets_config = sys.modules.get("datasets.config")
    if datasets_config is not None:
        _open(datasets_config, ("HF_DATASETS_OFFLINE", "HF_HUB_OFFLINE"))
    try:
        yield
    finally:
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        for module, attr, value in touched:
            setattr(module, attr, value)
        # A library first imported inside the block captured offline=False.
        if _env_offline(saved_env):
            hub = sys.modules.get("huggingface_hub.constants")
            if hub is not None and not any(module is hub for module, _, _ in touched):
                hub.HF_HUB_OFFLINE = True
            datasets_config = sys.modules.get("datasets.config")
            if datasets_config is not None and not any(module is datasets_config for module, _, _ in touched):
                for attr in ("HF_DATASETS_OFFLINE", "HF_HUB_OFFLINE"):
                    if hasattr(datasets_config, attr):
                        setattr(datasets_config, attr, True)


def download_files(src: Source, limits: DataLimits) -> list[Path]:
    """Fetch up to max_shards data files of src into the hub cache (checks free disk)."""
    import shutil
    import time

    from huggingface_hub import HfApi, hf_hub_download

    with allow_hub_download():
        api = HfApi()
        tree = {f.path: getattr(f, "size", 0) or 0
                for f in api.list_repo_tree(src.hf_path, repo_type="dataset", recursive=True, revision=src.revision)
                if hasattr(f, "size")}
        files = split_files(list(tree), src.subset, src.split)
        if not files:
            raise ValueError(f"{src.entry_id}: no data files for {src.subset}/{src.split} on the Hub")
        if limits.max_shards > 0:
            files = files[: limits.max_shards]
        need = sum(tree[f] for f in files) / 2**30
        free = shutil.disk_usage(hub_cache() if hub_cache().exists() else Path.home()).free / 2**30
        if free - need < limits.min_free_gb:
            raise ValueError(f"{src.entry_id}: download needs {need:.2f} GB, {free:.2f} GB free "
                             f"(keeps ≥ {limits.min_free_gb} GB); lower --max-shards or free disk")
        log(f"[data] {src.entry_id}: downloading {len(files)} file(s), {need:.2f} GB "
            f"({src.hf_path}{(' [' + src.subset + ']') if src.subset else ''} @{src.split}), "
            f"cache {format_mb(dataset_cache_bytes(src.hf_path))}")
        started = time.time()
        got = [Path(hf_hub_download(src.hf_path, f, repo_type="dataset", revision=src.revision)) for f in files]
        log(f"[data] {src.entry_id}: downloaded {len(got)} file(s) in {time.time() - started:.1f}s, "
            f"cache {format_mb(dataset_cache_bytes(src.hf_path))}")
        return got


def _slice_path(src: Source, want: int, seed: int, buffer: int) -> Path:
    import hashlib

    # Append the filter only when set, so older unfiltered slices keep their names.
    parts: list[Any] = [SLICE_VERSION, src.hf_path, src.subset, src.split, src.format,
                        src.conversation_field, src.columns, src.convert_spec, src.revision, want, seed, buffer]
    if src.row_filter:
        parts.append(src.row_filter)
    key = json.dumps(parts)
    return slices_dir() / f"{src.entry_id}__{hashlib.sha1(key.encode()).hexdigest()[:12]}.jsonl"


def _read_slice(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(x) for x in handle if x.strip()]


def _offline_slice(src: Source, want: int) -> Path | None:
    """A saved slice for this source when the exact sample is not on disk.

    The smallest file that still has ``want`` rows, else the largest. Only for an offline run:
    an online run streams a fresh sample instead of reusing a different seed or size.
    """
    if src.revision or src.convert_spec:
        return None
    root = slices_dir()
    if not root.is_dir():
        return None

    def n_lines(path: Path) -> int:
        with path.open() as handle:
            return sum(1 for line in handle if line.strip())

    counted = [(n_lines(p), p) for p in root.glob(f"{src.entry_id}__*.jsonl") if p.is_file()]
    if not counted:
        return None
    enough = [item for item in counted if item[0] >= want]
    return min(enough)[1] if enough else max(counted)[1]


def resolve_split_counts(total: int, n_train: int, n_eval: int) -> tuple[int, int]:
    """Resolve disjoint train/held-out counts; zero uses all remaining rows.

    With both limits full, reserve one fifth for held-out evaluation.
    """
    if total < 2:
        raise ValueError("need at least 2 rows for train+held-out")
    if n_train < 0 or n_eval < 0:
        raise ValueError("row limits must be nonnegative; 0 means full")
    if n_train == 0:
        heldout = min(n_eval, total - 1) if n_eval else max(1, total // 5)
        return total - heldout, heldout
    if n_eval == 0:
        train = min(n_train, total - 1)
        return train, total - train
    heldout = min(n_eval, max(1, total // 5), total - 1)
    return min(n_train, total - heldout), heldout


def load_rows(
    src: Source,
    n_train: int,
    n_eval: int,
    *,
    seed: int = 0,
    limits: DataLimits | None = None,
    progress: bool = False,
) -> tuple[list[dict], list[dict], dict]:
    """First n_train converted rows → train, next n_eval → held-out eval.

    Zero requests every remaining row. Full loads stream the complete Hub split,
    bypassing partial caches, saved slices, scan caps and timeouts.
    """
    import time

    from datasets import load_dataset
    from tqdm.auto import tqdm

    limits = limits or DataLimits()
    if limits.mode not in DATA_MODES:
        raise ValueError(f"data mode must be one of {DATA_MODES}")
    if n_train < 0 or n_eval < 0:
        raise ValueError("row limits must be nonnegative; 0 means full")
    full = n_train == 0 or n_eval == 0
    want = n_train + n_eval
    t0 = time.time()
    convert = make_converter(src)
    rows: list[dict] | None = None
    seen = bad = 0
    origin = ""
    timed_out = False

    def take(ds, timeout: float) -> list[dict]:
        nonlocal seen, bad, timed_out
        got: list[dict] = []
        bar = tqdm(total=None if full else want, desc=f"  {src.entry_id}", unit="row", disable=not progress,
                   leave=False, dynamic_ncols=True)
        start = time.time()
        # Unfiltered sources stop after a few extra rows. Filtered sources (a category
        # inside a shared Hub set) keep scanning until the timeout, or this cap.
        scan_cap = None if full else (200_000 if src.row_filter else want * 5 + 100)
        for row in itertools.islice(ds, scan_cap):
            seen += 1
            out = convert(dict(row))
            if out is None:
                bad += 1
            else:
                out["source"] = src.entry_id
                got.append(out)
                bar.update(1)
                if not full and len(got) >= want:
                    break
            if timeout and time.time() - start > timeout:
                timed_out = True
                log(f"[data] {src.entry_id}: stream timeout after {timeout:.0f}s "
                    f"with {len(got)}/{want} rows; keeping them")
                break
        bar.close()
        return got

    # 1) local hub-cache files (download mode fetches up to max_shards of them first)
    files: list[Path] = []
    if not full and limits.mode in ("auto", "download"):
        files = local_files(src)
        if not files and limits.mode == "download":
            files = download_files(src, limits)
    if files:
        mb = sum(f.stat().st_size for f in files) / 2**20
        log(f"[data] {src.entry_id}: local HF cache, {len(files)} file(s), {mb:.0f} MB")
        ds = load_dataset(_builder(str(files[0])), data_files=[str(f) for f in files],
                          split="train", streaming=True)
        # Local reads are cheap: a large buffer gives a near-uniform sample.
        ds = ds.shuffle(seed=seed, buffer_size=max(1000, 10 * want))
        rows, origin = take(ds, 0), "hf-cache"
        del ds

    # 2) saved slice, 3) Hub stream. Offline, a slice from another sample size is used
    # rather than failing the cell: the exact key includes the row count and seed.
    buffer = (limits.shuffle_buffer if full else min(limits.shuffle_buffer, max(100, 4 * want))) \
        if limits.shuffle_buffer > 0 else 0
    if rows is None and not full and not limits.refresh:
        path = _slice_path(src, want, seed, buffer)
        if path.is_file():
            rows, origin = _read_slice(path), "saved-slice"
            log(f"[data] {src.entry_id}: saved slice {path.name}")
        elif _hub_offline() and (alt := _offline_slice(src, want)):
            rows, origin = _read_slice(alt), "saved-slice"
            log(f"[data] {src.entry_id}: offline, exact sample not cached; "
                f"using saved slice {alt.name} ({len(rows)} rows, need {want})")
        if rows is not None:
            for row in rows:
                row.setdefault("source", src.entry_id)
    if rows is None:
        path = _slice_path(src, want, seed, buffer)
        cached = dataset_cache_bytes(src.hf_path)
        where = "not cached, downloading" if cached == 0 else "streaming"
        timeout = 0 if full else limits.stream_timeout
        log(f"[data] {src.entry_id}: {where} {'all' if full else want} rows from {src.hf_path}"
            f"{(' [' + src.subset + ']') if src.subset else ''} @{src.split} "
            f"(cache {format_mb(cached)}, shuffle buffer {buffer}, "
            f"timeout {timeout:.0f}s)")
        kw: dict[str, Any] = {"path": src.hf_path, "split": src.split, "streaming": True}
        if src.subset:
            kw["name"] = src.subset
        if src.revision:
            kw["revision"] = src.revision
        started = time.time()
        with allow_hub_download():
            ds = load_dataset(**kw)
            if buffer:
                ds = ds.shuffle(seed=seed, buffer_size=buffer)
            rows, origin = take(ds, timeout), "hub-stream"
            del ds
        log(f"[data] {src.entry_id}: hub read {len(rows)} rows in {time.time() - started:.1f}s, "
            f"cache {format_mb(dataset_cache_bytes(src.hf_path))}")
        if rows and not timed_out and not full:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    if not rows:
        raise ValueError(f"{src.entry_id}: 0 rows converted out of {seen} read ({origin})")
    if full:
        k = resolve_split_counts(len(rows), n_train, n_eval)[0]
    else:
        rows = rows[:want]
        # Short source: keep the train/eval proportion rather than starving eval.
        k = min(n_train, int(len(rows) * n_train / want)) if len(rows) < want else n_train
    stats = {
        "source": src.describe(),
        "origin": origin,
        "read": seen,
        "unconvertible": bad,
        "timed_out": timed_out,
        "train": k,
        "eval": len(rows) - k,
    }
    log(f"[data] {src.entry_id}: {k} train + {len(rows) - k} eval rows from {origin} "
        f"({bad} unconvertible) in {time.time() - t0:.1f}s")
    gc.collect()
    return rows[:k], rows[k:], stats


def load_jsonl_mix(
    path: Path | str,
    n_train: int,
    n_eval: int,
    *,
    seed: int = 0,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Train / held-out rows from a messages JSONL (synth output). Held-out is a cut of the file."""
    import random

    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"jsonl not found: {path}")
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            rows.append({"messages": msgs, "source": path.stem, "id": obj.get("id")})
    if not rows:
        raise SystemExit(f"no messages rows in {path}")
    rng = random.Random(seed)
    rng.shuffle(rows)
    if len(rows) < 2:
        raise SystemExit(f"{path}: need at least 2 rows for train+held-out")
    if len(rows) < n_train + n_eval:
        log(f"[data] jsonl has {len(rows)} rows; requested train={n_train} eval={n_eval}")
    n_train_use, n_eval_use = resolve_split_counts(len(rows), n_train, n_eval)
    train = rows[:n_train_use]
    evals = rows[n_train_use : n_train_use + n_eval_use]
    stats = [
        {
            "source": f"jsonl:{path}",
            "origin": "jsonl",
            "rows_file": len(rows),
            "train": len(train),
            "eval": len(evals),
            "path": str(path),
        }
    ]
    return train, evals, stats


def load_mix(
    sources: list[Source],
    n_train: int,
    n_eval: int,
    *,
    seed: int = 0,
    limits: DataLimits | None = None,
    progress: bool = False,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Equal share per source (n_train // k each). Returns (train, eval, per-source stats)."""
    import random

    if n_train < 0 or n_eval < 0:
        raise ValueError("row limits must be nonnegative; 0 means full")
    if not sources:
        raise SystemExit("no trainable sources resolved")
    k = len(sources)
    train: list[dict] = []
    evals: list[dict] = []
    stats: list[dict] = []
    for i, src in enumerate(sources):
        try:
            tr, ev, st = load_rows(
                src,
                max(1, n_train // k) if n_train else 0,
                max(1, n_eval // k) if n_eval else 0,
                seed=seed + i,
                limits=limits,
                progress=progress,
            )
        except Exception as exc:  # noqa: BLE001 — one bad source should not kill the mix
            if n_train == 0 or n_eval == 0:
                raise RuntimeError(f"full dataset load failed for {src.entry_id}") from exc
            stats.append({"source": src.describe(), "error": f"{type(exc).__name__}: {exc}"})
            print(f"warn: skip {src.entry_id}: {exc}", file=sys.stderr)
            continue
        train += tr
        evals += ev
        stats.append(st)
    if not train:
        raise SystemExit("every source failed to load; see stats")
    random.Random(seed).shuffle(train)
    if n_train and len(train) > n_train:
        if n_eval == 0:
            evals.extend(train[n_train:])
        train = train[:n_train]
    if n_eval and len(evals) > n_eval:
        if n_train == 0:
            train.extend(evals[n_eval:])
        evals = evals[:n_eval]
    train_counts = Counter(row.get("source") for row in train)
    eval_counts = Counter(row.get("source") for row in evals)
    source_ids = {source.describe(): source.entry_id for source in sources}
    for stat in stats:
        if "train" in stat:
            source_id = source_ids[stat["source"]]
            stat.update(train=train_counts[source_id], eval=eval_counts[source_id])
    return train, evals, stats


# ---------------------------------------------------------------- eval tasks


def domain_tasks(domain: str, *, roles: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
    """lm-eval task names for a domain's eval_benchmarks, and the benchmarks skipped (no lm-eval task)."""
    return lm_eval_tasks(domain_eval_benchmarks(load_catalog(), domain), load_benchmarks(), roles)


def eval_domains(domain: str | None, sources: list[Source]) -> list[str]:
    """Catalog domains whose benchmarks a cell must not train on: its domain, else its sources' domains."""
    if domain:
        return [domain]
    domains = load_catalog().get("domains") or {}
    entries = all_entries()
    return sorted({entries[s.entry_id].get("domain") for s in sources} & set(domains))


def cell_tasks(domain: str | None, sources: list[Source], tasks: list[str] = (),
               extra: list[str] = ()) -> tuple[list[str], list[str]]:
    """A cell's lm-eval tasks (explicit, else its eval domains' benchmarks, then ``extra``) and the benchmarks skipped."""
    out, skipped = list(tasks), []
    if not out:
        for name in eval_domains(domain, sources):
            found, missed = domain_tasks(name)
            out += [t for t in found if t not in out]
            skipped += missed
    out += [t for t in extra if t not in out]
    return out, skipped


def build_benchmark_index(domains: list[str]) -> tuple[BenchmarkIndex, dict]:
    """Index every eval split the domains' eval_benchmarks name (any role), and per-benchmark load stats.

    A benchmark whose set cannot be loaded is recorded with its error, not raised: the report
    then says which items were never checked.
    """
    import time

    from datasets import load_dataset

    index = BenchmarkIndex()
    stats: dict[str, dict] = {}
    catalog = load_catalog()
    for domain in domains:
        for row in domain_eval_benchmarks(catalog, domain):
            for ev in row.get("eval") or []:
                bid = ev.get("benchmark")
                if bid in stats:
                    continue
                if not ev.get("hf_path"):
                    stats[bid] = {"error": "no hf_path in the catalog"}
                    continue
                label = describe_dataset({"hf_path": ev["hf_path"], "subset": ev.get("subset"),
                                           "split": ev.get("split") or "test"})
                cached = dataset_cache_bytes(ev["hf_path"])
                log(f"[data] {bid}: loading {label} "
                    f"({'cache ' + format_mb(cached) if cached else 'not cached, downloading'})")
                started = time.time()
                try:
                    with allow_hub_download():
                        ds = load_dataset(
                            ev["hf_path"], ev.get("subset"), split=_strip_slice(ev.get("split") or "test"),
                        )
                except Exception as exc:  # noqa: BLE001 — record, keep checking the other benchmarks
                    stats[bid] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                    log(f"[data] {bid}: failed in {time.time() - started:.1f}s — {type(exc).__name__}: {exc}")
                    continue
                kept = sum(index.add(bid, i, item_text(dict(item))) for i, item in enumerate(ds))
                n_items = len(ds)
                del ds
                stats[bid] = {"items": n_items, "indexed": kept}
                log(f"[data] {bid}: {n_items} items, {kept} indexed in {time.time() - started:.1f}s, "
                    f"cache {format_mb(dataset_cache_bytes(ev['hf_path']))}")
    gc.collect()
    unchecked = [bid for bid, st in stats.items() if "error" in st]
    if unchecked:
        log(f"[overlap] benchmarks not checked (load failed): {', '.join(unchecked)}")
    return index, stats


def check_overlap(domains: list[str], rows: list[dict]) -> dict:
    """Overlap report of rows against the domains' benchmark items, with per-benchmark load stats."""
    index, stats = build_benchmark_index(domains)
    report = {"domains": domains, "benchmarks": stats, **overlap_report(index, rows)}
    if report["rows_exact"] or report["rows_near"]:
        log(f"[overlap] WARNING: {report['rows_exact']} exact + {report['rows_near']} near-duplicate rows "
            f"of {report['rows_checked']} overlap eval items: {report['by_benchmark']}")
    else:
        log(f"[overlap] no overlap: {report['rows_checked']} rows vs {report['items_indexed']} eval items")
    return report


def is_score(key: str, value: object) -> bool:
    """True for an lm-eval result entry that is a score, not a count or a standard error."""
    return isinstance(value, (int, float)) and "stderr" not in key and key not in ("sample_len", "samples")


def headline_metric(task: str, metrics: dict) -> tuple[str | None, float | None]:
    """Pick the benchmarks.yaml headline metric, else the first numeric non-stderr one."""
    spec = load_benchmarks().get(task) or {}
    key = spec.get("metric")
    if key and isinstance(metrics.get(key), (int, float)):
        return key, float(metrics[key])
    for k, v in metrics.items():
        if is_score(k, v):
            return k, float(v)
    return None, None


def compare_scores(base: dict, tuned: dict) -> dict:
    """Per task: headline metric base, tuned and delta, plus the same for every score under ``metrics``.

    ``base`` and ``tuned`` map task -> {"metrics": {key: value}}.
    """

    def row(b: float | None, t: float | None) -> dict:
        out = {"base": b, "tuned": t}
        if b is not None and t is not None:
            out["delta"] = round(t - b, 4)
        return out

    tasks = {}
    for task in sorted(set(base) | set(tuned)):
        b = (base.get(task) or {}).get("metrics") or {}
        t = (tuned.get(task) or {}).get("metrics") or {}
        metric, _ = headline_metric(task, t or b)
        scores = {k: row(b.get(k), t.get(k)) for k, v in {**b, **t}.items() if is_score(k, v)}
        tasks[task] = {"metric": metric, **scores.get(metric, row(None, None)), "metrics": scores}
    return tasks


# ---------------------------------------------------------------- CLI


def _cmd_list(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    if not args.domain:
        print("catalogs/ domain mixes (use --domain):")
        for name, dom in (catalog.get("domains") or {}).items():
            srcs, skipped = domain_sources(name)
            tasks, _ = domain_tasks(name)
            print(
                f"  {name:10s} trainable={len(srcs)} skipped={len(skipped)} "
                f"lm-eval tasks={len(tasks)}  — {dom.get('description', '').strip()[:70]}"
            )
        print("\ninventory domains (use --sources): "
              + ", ".join(p.stem for p in sorted(INVENTORY_DIR.glob("*.yaml")) if p.stem != "index"))
        return 0
    print(f"entries for domain {args.domain!r} (✓ trainable here, · not):")
    for eid, entry in all_entries().items():
        if entry.get("domain") != args.domain:
            continue
        try:
            src = source_from_entry(entry)
            print(f"  ✓ {src.describe()}")
        except ValueError as exc:
            print(f"  · {exc}")
    return 0


def _cmd_preview(args: argparse.Namespace) -> int:
    if args.sources:
        sources = sources_by_ids([s.strip() for s in args.sources.split(",") if s.strip()])
    else:
        sources, skipped = domain_sources(args.domain, halo_only=args.halo_only)
        for s in skipped:
            print(f"skip {s}")
    train, evals, stats = load_mix(sources, args.n * len(sources), len(sources),
                                   limits=DataLimits(mode=args.data_mode, shuffle_buffer=0))
    print(json.dumps(stats, indent=2))
    for row in train[: args.n * len(sources)]:
        print(f"\n--- {row['source']} ---")
        for m in row["messages"]:
            print(f"[{m['role']}] {m['content'][:300]!r}")
    return 0


def _resolve(args: argparse.Namespace) -> list[Source]:
    if getattr(args, "sources", None):
        return sources_by_ids([x.strip() for x in args.sources.split(",") if x.strip()])
    return domain_sources(args.domain)[0]


def _cmd_cache(args: argparse.Namespace) -> int:
    slices = sorted(slices_dir().glob("*.jsonl")) if slices_dir().is_dir() else []
    print(f"hub cache: {hub_cache()}\nsaved slices: {slices_dir()}\n")
    for src in _resolve(args):
        files = local_files(src)
        mb = sum(f.stat().st_size for f in files) / 2**20
        n_sl = sum(1 for p in slices if p.name.startswith(src.entry_id + "__"))
        where = f"LOCAL {len(files)} file(s) {mb:.0f} MB" if files else "not local (streams from Hub)"
        print(f"  {src.entry_id:28s} {where}; {n_sl} saved slice(s)")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    limits = DataLimits(mode="download", max_shards=args.max_shards, min_free_gb=args.min_free_gb)
    rc = 0
    for src in _resolve(args):
        if local_files(src):
            print(f"  {src.entry_id}: already local")
            continue
        try:
            got = download_files(src, limits)
            print(f"  {src.entry_id}: {len(got)} file(s) → {got[0].parent}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {src.entry_id}: FAILED {exc}")
            rc = 1
    return rc


def _cmd_overlap(args: argparse.Namespace) -> int:
    sources = _resolve(args)
    train, evals, _ = load_mix(sources, args.n, len(sources), limits=DataLimits(mode=args.data_mode))
    report = check_overlap(eval_domains(args.domain, sources), train + evals)
    print(json.dumps(report, indent=2))
    return 1 if report["rows_exact"] or report["rows_near"] else 0


def _cmd_tasks(args: argparse.Namespace) -> int:
    tasks, skipped = domain_tasks(args.domain)
    print(json.dumps({"domain": args.domain, "tasks": tasks, "skipped": skipped}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    lp = sub.add_parser("list", help="domains, or entries of one domain")
    lp.add_argument("--domain")
    pp = sub.add_parser("preview", help="stream + convert a few rows (CPU)")
    g = pp.add_mutually_exclusive_group(required=True)
    g.add_argument("--domain")
    g.add_argument("--sources", help="comma-separated entry ids")
    pp.add_argument("-n", type=int, default=2, help="rows per source")
    pp.add_argument("--halo-only", action="store_true")
    pp.add_argument("--data-mode", default="auto", choices=DATA_MODES)
    op = sub.add_parser("overlap", help="exact / 13-gram overlap of train rows with the domain's eval sets")
    og = op.add_mutually_exclusive_group(required=True)
    og.add_argument("--domain")
    og.add_argument("--sources", help="comma-separated entry ids")
    op.add_argument("-n", type=int, default=5000, help="train rows to check, split over the sources")
    op.add_argument("--data-mode", default="auto", choices=DATA_MODES)
    tp = sub.add_parser("tasks", help="lm-eval tasks for a domain")
    tp.add_argument("--domain", required=True)
    cp = sub.add_parser("cache", help="which sources are already local (no network)")
    cg = cp.add_mutually_exclusive_group(required=True)
    cg.add_argument("--domain")
    cg.add_argument("--sources")
    dp = sub.add_parser("download", help="fetch a few data files per source into the HF cache")
    dg = dp.add_mutually_exclusive_group(required=True)
    dg.add_argument("--domain")
    dg.add_argument("--sources")
    dp.add_argument("--max-shards", type=int, default=1, help="files per source (0 = all)")
    dp.add_argument("--min-free-gb", type=float, default=2.0)
    args = p.parse_args(argv)
    return {"list": _cmd_list, "preview": _cmd_preview, "tasks": _cmd_tasks, "overlap": _cmd_overlap,
            "cache": _cmd_cache, "download": _cmd_download}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

