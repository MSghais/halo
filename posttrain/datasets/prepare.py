#!/usr/bin/env python3
"""Convert a non-halo_ready domain's train sources and publish Hub datasets for Halo.

Writes ``datasets/out/ready/<domain>.yaml`` listing Hub ids compose can use when the
catalog still has ``halo_ready: false``. One public repo per source so licenses stay
separate. Idempotent: a sidecar whose revisions match the catalog skips upload.

    uv sync --group local
    uv run --group local python datasets/prepare.py --domain medicine
    uv run --group local python datasets/prepare.py --domain medicine --limit 200
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

try:
    import yaml
except ImportError:  # pragma: no cover
    print("PyYAML required", file=sys.stderr)
    raise SystemExit(2) from None

DATASETS_DIR = Path(__file__).resolve().parent
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

import contamination  # noqa: E402
import convert as convert_mod  # noqa: E402
from catalog_lib import (  # noqa: E402
    as_list,
    halo_snippet,
    load_catalog,
    load_ready_sidecar,
    ready_sidecar_path,
    write_ready_sidecar,
)

OUT_DIR = DATASETS_DIR / "out"
POSTTRAIN_DIR = DATASETS_DIR.parent
REPO_ROOT = POSTTRAIN_DIR.parent
HUB_TRAIN = "data/train.jsonl"
DEFAULT_REPO_PREFIX = "halo-ft"


def checkout_relative_jsonl(path: Path) -> str:
    """Repo-root-relative path Halo / Modal can mount (``posttrain/datasets/out/...``)."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(resolved)


class HubApi(Protocol):
    def whoami(self) -> dict: ...

    def create_repo(self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool) -> Any: ...

    def upload_file(
        self,
        *,
        path_or_fileobj: str | Path,
        path_in_repo: str,
        repo_id: str,
        repo_type: str,
        commit_message: str,
    ) -> Any: ...


ConvertFn = Callable[..., Path]


def require_publishable_license(entry_id: str, license_value: object) -> str:
    """Return a publishable license string; raise when missing, unresolved, or non-commercial."""
    if license_value is None:
        raise ValueError(f"{entry_id}: missing license; refuse to publish")
    text = str(license_value).strip()
    if not text or text.casefold() in {"unresolved", "none", "null", "unknown"}:
        raise ValueError(f"{entry_id}: unresolved license {text!r}; refuse to publish")
    tokens = {part for part in text.casefold().replace("_", "-").split("-") if part}
    if "nc" in tokens or "noncommercial" in text.casefold().replace("-", "").replace(" ", ""):
        raise ValueError(f"{entry_id}: non-commercial license {text!r}; refuse to publish")
    return text


def entry_needs_prepare(entry: dict, src: dict) -> bool:
    """True when compose cannot paste this train_sources row as a Halo dataset ref today."""
    if not src.get("include_in_halo", True):
        return True
    train = entry.get("train") or {}
    if not entry.get("halo_ready"):
        return True
    if not halo_snippet(train):
        return True
    return False


def domain_prepare_entries(catalog: dict, domain_id: str) -> list[dict]:
    """Catalog entries that must be converted or recorded before compose can train the domain."""
    domains = catalog.get("domains") or {}
    if domain_id not in domains:
        known = ", ".join(sorted(domains)) or "(none)"
        raise ValueError(f"unknown domain: {domain_id}; known: {known}")
    by_id = {e["id"]: e for e in catalog.get("entries") or [] if e.get("id")}
    out: list[dict] = []
    seen: set[str] = set()
    for src in domains[domain_id].get("train_sources") or []:
        ref = src.get("ref")
        if not ref or ref in seen:
            continue
        ent = by_id.get(ref)
        if ent is None:
            raise ValueError(f"domain {domain_id!r} train_sources ref {ref!r} has no catalog entry")
        if not entry_needs_prepare(ent, src):
            continue
        if not (ent.get("train") or {}).get("hf_path"):
            raise ValueError(f"{ref}: no train.hf_path")
        seen.add(ref)
        out.append(ent)
    if not out:
        raise ValueError(f"domain {domain_id!r} has no train sources that need prepare")
    return out


def require_converter(entry: dict) -> None:
    """Raise when the entry cannot become messages (already-messages format is fine)."""
    train = entry.get("train") or {}
    if train.get("format") == "messages":
        return
    spec = train.get("convert") or {}
    kind = str(spec.get("kind") or "").strip()
    fmt = str(train.get("format") or "").strip()
    if kind in convert_mod.SPECIAL_CONVERT_KINDS or fmt in {"harbor", "preference_pairs"}:
        return
    try:
        convert_mod.detect_converter(entry)
    except ValueError as exc:
        raise ValueError(f"{entry.get('id')}: {exc}") from exc


def messages_hub_ref(entry: dict) -> str:
    """Hub dataset ref for an entry that already ships messages."""
    train = entry.get("train") or {}
    existing = halo_snippet(train)
    if existing:
        refs = as_list(existing)
        if refs:
            return str(refs[0])
    path = train["hf_path"]
    subset = train.get("subset")
    split = train.get("split") or "train"
    if subset:
        return f"{path}:{subset}@{split}"
    return f"{path}@{split}"


def default_repo_id(owner: str, domain: str, entry_id: str, *, prefix: str = DEFAULT_REPO_PREFIX) -> str:
    return f"{owner}/{prefix}-{domain}-{entry_id}"


def sidecar_matches(
    sidecar: dict | None,
    *,
    domain_id: str,
    entries: list[dict],
) -> bool:
    """True when the sidecar lists every entry at the catalog revision."""
    if not sidecar or sidecar.get("domain") != domain_id:
        return False
    by_id = {row.get("entry_id"): row for row in sidecar.get("sources") or []}
    hub = as_list(sidecar.get("halo_dataset"))
    if len(hub) < len(entries):
        return False
    for ent in entries:
        eid = ent["id"]
        row = by_id.get(eid)
        if not row or not row.get("repo_id"):
            return False
        catalog_rev = (ent.get("revision") or (ent.get("train") or {}).get("revision"))
        if row.get("revision") != catalog_rev:
            return False
    return True


def eval_overlap_sources(catalog: dict, domain_id: str) -> list[dict]:
    """``{hf_path, split, subset}`` rows for the domain's held-out eval benchmarks."""
    domains = catalog.get("domains") or {}
    by_id = {e["id"]: e for e in catalog.get("entries") or [] if e.get("id")}
    out: list[dict] = []
    seen: set[tuple[str, str, str | None]] = set()
    for row in (domains.get(domain_id) or {}).get("eval_benchmarks") or []:
        ent = by_id.get(row.get("ref"))
        if not ent:
            continue
        for ev in ent.get("eval") or []:
            hf_path = ev.get("hf_path")
            if not hf_path:
                continue
            split = ev.get("split") or "test"
            subset = ev.get("subset")
            key = (hf_path, split, subset)
            if key in seen:
                continue
            seen.add(key)
            out.append({"hf_path": hf_path, "split": split, "subset": subset})
    return out


def build_domain_eval_index(
    catalog: dict,
    domain_id: str,
    *,
    stream_rows: Callable[..., list[dict]] | None = None,
) -> contamination.BenchmarkIndex:
    """Index every held-out eval item for the domain; a load failure raises."""
    stream = stream_rows or convert_mod.stream_rows
    index = contamination.BenchmarkIndex()
    for src in eval_overlap_sources(catalog, domain_id):
        rows = stream(
            src["hf_path"],
            split=src["split"],
            subset=src.get("subset"),
            n=None,
        )
        for i, row in enumerate(rows):
            index.add(src["hf_path"], i, contamination.item_text(row))
    return index


def drop_overlap_jsonl(
    src: Path,
    dest: Path,
    index: contamination.BenchmarkIndex,
) -> dict[str, int]:
    """Copy ``src`` to ``dest``, dropping rows that match the eval index."""
    written = 0
    dropped = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open(encoding="utf-8") as fin, dest.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if index and index.match(contamination.row_text(row)):
                dropped += 1
                continue
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return {"n_written": written, "n_dropped_overlap": dropped}


def count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def dataset_card(
    *,
    domain: str,
    entry_id: str,
    source_hf_path: str,
    revision: str | None,
    split: str,
    license_value: str,
    n_rows: int,
    held_out: list[dict],
) -> str:
    held_lines = "\n".join(
        f"- `{row['hf_path']}` split `{row['split']}`"
        + (f" subset `{row['subset']}`" if row.get("subset") else "")
        for row in held_out
    ) or "- (none listed)"
    rev = revision or "(unpinned)"
    return (
        f"---\n"
        f"license: {license_value}\n"
        f"task_categories:\n- text-generation\n"
        f"tags:\n- halo-competition\n- messages\n- {domain}\n"
        f"pretty_name: Halo FT {domain} / {entry_id}\n"
        f"---\n\n"
        f"# Halo competition — `{domain}` / `{entry_id}`\n\n"
        f"Converted train split for the White Circle Halo Competition. "
        f"Rows are Halo SFT `messages` (user + assistant).\n\n"
        f"- Source: [`{source_hf_path}`](https://huggingface.co/datasets/{source_hf_path}) "
        f"revision `{rev}`, split `{split}`\n"
        f"- Rows: {n_rows}\n"
        f"- License: `{license_value}` (follows the source)\n\n"
        f"## Held-out splits never mixed into train\n\n"
        f"{held_lines}\n\n"
        f"Near-duplicate overlap with those benchmarks was dropped at conversion time.\n"
    )


def publish_messages_jsonl(
    *,
    api: HubApi,
    repo_id: str,
    train_path: Path,
    card: str,
    private: bool,
    commit_message: str,
) -> dict[str, Any]:
    """Create the dataset repo and upload train JSONL + README."""
    rows = count_jsonl_rows(train_path)
    if rows < 1:
        raise ValueError(f"refusing to publish empty train file: {train_path}")
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    update = getattr(api, "update_repo_settings", None) or getattr(api, "update_repo_visibility", None)
    if update is not None:
        try:
            update(repo_id, private=private, repo_type="dataset")
        except TypeError:
            update(repo_id, private=private)
    readme = train_path.with_suffix(".README.md")
    readme.write_text(card, encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(readme),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"{commit_message} card",
    )
    api.upload_file(
        path_or_fileobj=str(train_path),
        path_in_repo=HUB_TRAIN,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"{commit_message} train ({rows} rows)",
    )
    return {"repo_id": repo_id, "n_rows": rows, "private": private, "url": f"https://huggingface.co/datasets/{repo_id}"}


def prepare_domain(
    domain_id: str,
    *,
    catalog: dict | None = None,
    limit: int | None = None,
    out_dir: Path = OUT_DIR,
    repo_prefix: str = DEFAULT_REPO_PREFIX,
    private: bool = False,
    force: bool = False,
    require_hub: bool = False,
    local_only: bool = False,
    token: str | None = None,
    api: HubApi | None = None,
    convert_entry: ConvertFn | None = None,
    stream_rows: Callable[..., list[dict]] | None = None,
    owner: str | None = None,
) -> dict[str, Any]:
    """Convert, decontaminate, and publish every train source the domain still needs.

    When ``HF_TOKEN`` is unset, writes checkout-relative JSONL paths into the sidecar so
    Modal can train from the mounted ``posttrain/`` tree. Pass ``require_hub=True`` to
    refuse that fallback (competition publish). ``local_only=True`` skips Hub even with a token.
    """
    catalog = catalog if catalog is not None else load_catalog()
    domains = catalog.get("domains") or {}
    if domain_id not in domains:
        known = ", ".join(sorted(domains)) or "(none)"
        raise ValueError(f"unknown domain: {domain_id}; known: {known}")
    dom = domains[domain_id]
    if dom.get("halo_ready"):
        return {"status": "already_ready", "domain": domain_id, "halo_dataset": as_list(dom.get("halo_dataset"))}

    entries = domain_prepare_entries(catalog, domain_id)
    for ent in entries:
        require_publishable_license(ent["id"], ent.get("license"))
        require_converter(ent)

    existing = load_ready_sidecar(domain_id)
    if not force and sidecar_matches(existing, domain_id=domain_id, entries=entries):
        return {
            "status": "reused",
            "domain": domain_id,
            "halo_dataset": as_list(existing.get("halo_dataset")),
            "sidecar": str(ready_sidecar_path(domain_id)),
        }

    convert_fn = convert_entry or convert_mod.convert_entry
    held_out = eval_overlap_sources(catalog, domain_id)
    index = build_domain_eval_index(catalog, domain_id, stream_rows=stream_rows)

    needs_upload = any((ent.get("train") or {}).get("format") != "messages" for ent in entries)
    key = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    publish_hub = bool(needs_upload and not local_only and (api is not None or key))
    if needs_upload and require_hub and not publish_hub and api is None:
        raise RuntimeError(
            "HF_TOKEN is unset; prepare runs on this machine before Modal, so the Modal "
            "`huggingface` secret is not visible here. Set HF_TOKEN in posttrain/.env "
            "(or the environment), or omit --require-hub to train from local JSONL mounted "
            "into Modal."
        )
    if publish_hub and api is None:
        from huggingface_hub import HfApi  # noqa: PLC0415

        api = HfApi(token=key)
    elif needs_upload and not publish_hub:
        print(
            "note: HF_TOKEN unset (or --local-only); writing local JSONL for Modal mount "
            "(posttrain/datasets/out/). Set HF_TOKEN in posttrain/.env to publish Hub datasets. "
            "The Modal huggingface secret is only available inside Modal, not during prepare.",
            file=sys.stderr,
        )
    who = owner
    if who is None and api is not None:
        who = api.whoami()["name"]
    if who is None:
        who = "local"

    source_rows: list[dict[str, Any]] = []
    halo_dataset: list[str] = []
    by_id = {e["id"]: e for e in catalog.get("entries") or [] if e.get("id")}
    for src in dom.get("train_sources") or []:
        ref = src.get("ref")
        ent = by_id.get(ref)
        if ent is None:
            continue
        if not entry_needs_prepare(ent, src):
            for item in as_list(halo_snippet(ent.get("train"))):
                if item not in halo_dataset:
                    halo_dataset.append(str(item))
            continue

        train = ent.get("train") or {}
        license_value = require_publishable_license(ent["id"], ent.get("license"))
        revision = ent.get("revision") or train.get("revision")
        if train.get("format") == "messages":
            repo_id = messages_hub_ref(ent)
            source_rows.append(
                {
                    "entry_id": ent["id"],
                    "repo_id": repo_id,
                    "revision": revision,
                    "license": license_value,
                    "source_hf_path": train.get("hf_path"),
                    "split": train.get("split") or "train",
                    "converted": False,
                    "n_rows": None,
                }
            )
            halo_dataset.append(repo_id)
            continue

        raw_path = convert_fn(ent["id"], n=limit, out_dir=out_dir)
        clean_path = out_dir / f"{ent['id']}.ready.messages.jsonl"
        stats = drop_overlap_jsonl(raw_path, clean_path, index)
        if stats["n_written"] < 1:
            raise ValueError(f"{ent['id']}: converted JSONL is empty after overlap drop")

        if publish_hub and api is not None:
            repo_id = default_repo_id(who, domain_id, ent["id"], prefix=repo_prefix)
            card = dataset_card(
                domain=domain_id,
                entry_id=ent["id"],
                source_hf_path=train["hf_path"],
                revision=revision,
                split=train.get("split") or "train",
                license_value=license_value,
                n_rows=stats["n_written"],
                held_out=held_out,
            )
            published = publish_messages_jsonl(
                api=api,
                repo_id=repo_id,
                train_path=clean_path,
                card=card,
                private=private,
                commit_message=f"halo-ft {domain_id}/{ent['id']}",
            )
            source_rows.append(
                {
                    "entry_id": ent["id"],
                    "repo_id": repo_id,
                    "revision": revision,
                    "license": license_value,
                    "source_hf_path": train.get("hf_path"),
                    "split": train.get("split") or "train",
                    "converted": True,
                    "published": True,
                    "n_rows": published["n_rows"],
                    "n_dropped_overlap": stats["n_dropped_overlap"],
                    "url": published["url"],
                }
            )
            halo_dataset.append(repo_id)
            continue

        local_ref = checkout_relative_jsonl(clean_path)
        source_rows.append(
            {
                "entry_id": ent["id"],
                "repo_id": local_ref,
                "revision": revision,
                "license": license_value,
                "source_hf_path": train.get("hf_path"),
                "split": train.get("split") or "train",
                "converted": True,
                "published": False,
                "n_rows": stats["n_written"],
                "n_dropped_overlap": stats["n_dropped_overlap"],
                "local_path": local_ref,
            }
        )
        halo_dataset.append(local_ref)

    status = "prepared" if publish_hub else "prepared_local"
    payload = {
        "domain": domain_id,
        "halo_dataset": halo_dataset,
        "sources": source_rows,
        "private": private,
        "published": publish_hub,
        "prepared_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": limit,
    }
    path = write_ready_sidecar(domain_id, payload)
    return {"status": status, "domain": domain_id, "halo_dataset": halo_dataset, "sidecar": str(path), **payload}


def domain_is_halo_ready(domain_id: str, catalog: dict | None = None) -> bool:
    """True when the catalog marks the domain halo_ready (no prepare needed)."""
    catalog = catalog if catalog is not None else load_catalog()
    dom = (catalog.get("domains") or {}).get(domain_id) or {}
    return bool(dom.get("halo_ready"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", required=True, help="catalog domain id")
    p.add_argument(
        "--check-ready",
        action="store_true",
        help="exit 0 if domain is halo_ready, 1 if prepare is needed (no convert)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="max rows per source (0 = full train split)",
    )
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--repo-prefix", default=DEFAULT_REPO_PREFIX)
    p.add_argument("--private", action="store_true", help="create private Hub repos (draft only)")
    p.add_argument("--force", action="store_true", help="re-convert and re-upload even when the sidecar matches")
    p.add_argument(
        "--local-only",
        action="store_true",
        help="never publish; write checkout-relative JSONL paths for Modal mount",
    )
    p.add_argument(
        "--require-hub",
        action="store_true",
        help="fail when HF_TOKEN is unset instead of falling back to local JSONL",
    )
    args = p.parse_args(argv)
    if args.check_ready:
        try:
            return 0 if domain_is_halo_ready(args.domain) else 1
        except Exception as exc:  # noqa: BLE001
            print(f"prepare failed: {exc}", file=sys.stderr)
            return 2
    limit = None if args.limit == 0 else args.limit
    try:
        result = prepare_domain(
            args.domain,
            limit=limit,
            out_dir=args.out_dir,
            repo_prefix=args.repo_prefix,
            private=args.private,
            force=args.force,
            local_only=args.local_only,
            require_hub=args.require_hub,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"prepare failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: result[k] for k in ("status", "domain", "halo_dataset", "sidecar") if k in result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
