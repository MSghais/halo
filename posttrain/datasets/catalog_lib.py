"""Shared catalog load / resolve helpers for Halo competition datasets.

Used by ``list_catalog.py``, ``scripts/compose_config.py``, ``experiments.py``, the Modal
release app and ``small_train/``. Also the one mapping from a domain's eval benchmarks to
lm-eval task names (through ``hub/benchmarks.yaml``).

The active registry lives under ``catalogs/``: an index ``catalog.yaml`` with ``includes``
plus one folder per domain mix (``entries.yaml`` + ``domain.yaml``). ``load_catalog``
merges those packs into one ``entries[]`` + ``domains{}`` document. A path without
``includes`` (candidates, tests, ``list_catalog --catalog``) still loads as a single file.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

DATASETS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DATASETS_DIR.parents[1]
CATALOGS_DIR = DATASETS_DIR / "catalogs"
CATALOG_PATH = CATALOGS_DIR / "catalog.yaml"
BENCHMARKS_PATH = DATASETS_DIR.parent / "hub" / "benchmarks.yaml"
READY_DIR = DATASETS_DIR / "out" / "ready"
# Agent-trace ``train.format`` values (renderers in ``agent_traces``): a domain lists these
# under ``trace_sources``, and ``compose_config.py --traces-mix domain`` adds them to a mix.
TRACE_EVENTS_FORMAT = "claude_code_events"
TRACE_MESSAGES_FORMAT = "tool_messages"
TRACE_FORMATS = (TRACE_EVENTS_FORMAT, TRACE_MESSAGES_FORMAT)


def require_yaml() -> None:
    if yaml is None:
        raise SystemExit("PyYAML required: pip install pyyaml")


def _read_yaml(path: Path) -> dict:
    require_yaml()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def iter_catalog_files(index_path: Path | None = None) -> Iterator[Path]:
    """Yield the index and every included domain pack file under ``catalogs/``."""
    index = index_path or CATALOG_PATH
    yield index
    data = _read_yaml(index)
    includes = data.get("includes") or []
    root = index.parent
    for name in includes:
        pack = root / name
        yield pack / "entries.yaml"
        yield pack / "domain.yaml"


def merge_catalog_packs(index_path: Path, index: dict) -> dict:
    """Merge ``includes`` domain folders into one catalog dict. Fail loud on collisions."""
    includes = index.get("includes")
    if not includes:
        raise ValueError(f"{index_path}: includes list is empty")
    if not isinstance(includes, list):
        raise ValueError(f"{index_path}: includes must be a list of domain directory names")

    root = index_path.parent
    entries: list[dict] = []
    domains: dict[str, dict] = {}
    seen_ids: set[str] = set()

    for name in includes:
        if not isinstance(name, str) or not name or "/" in name or name in (".", ".."):
            raise ValueError(f"{index_path}: invalid include name {name!r}")
        pack = root / name
        if not pack.is_dir():
            raise FileNotFoundError(f"{index_path}: include {name!r} is not a directory under {root}")

        domain_path = pack / "domain.yaml"
        if not domain_path.is_file():
            raise FileNotFoundError(f"missing domain pack file: {domain_path}")
        domain_body = _read_yaml(domain_path)
        if name in domains:
            raise ValueError(f"duplicate domain key {name!r} while merging {index_path}")
        domains[name] = domain_body

        entries_path = pack / "entries.yaml"
        if entries_path.is_file():
            pack_entries = _read_yaml(entries_path).get("entries") or []
        else:
            pack_entries = []
        if not isinstance(pack_entries, list):
            raise ValueError(f"{entries_path}: entries must be a list")
        for ent in pack_entries:
            if not isinstance(ent, dict):
                raise ValueError(f"{entries_path}: each entry must be a mapping")
            eid = ent.get("id")
            if not eid:
                raise ValueError(f"{entries_path}: entry missing id")
            if eid in seen_ids:
                raise ValueError(f"duplicate entry id {eid!r} while merging {index_path}")
            seen_ids.add(eid)
            entries.append(ent)

    out = {k: v for k, v in index.items() if k != "includes"}
    out["entries"] = entries
    out["domains"] = domains
    return out


def load_catalog(path: Path | None = None) -> dict:
    """Load a single-file catalog or merge ``catalogs/`` packs when ``includes`` is set."""
    require_yaml()
    target = path or CATALOG_PATH
    if target.is_dir():
        index_path = target / "catalog.yaml"
        index = _read_yaml(index_path)
        if "includes" not in index:
            raise ValueError(f"{index_path}: directory load requires includes")
        return merge_catalog_packs(index_path, index)

    data = _read_yaml(target)
    if data.get("includes"):
        return merge_catalog_packs(target, data)
    return data


def ready_sidecar_path(domain_id: str) -> Path:
    """Path of the prepare sidecar for a domain (gitignored under datasets/out/)."""
    return READY_DIR / f"{domain_id}.yaml"


def load_ready_sidecar(domain_id: str, path: Path | None = None) -> dict | None:
    """Load ``out/ready/<domain>.yaml`` when present; otherwise None."""
    require_yaml()
    target = path or ready_sidecar_path(domain_id)
    if not target.is_file():
        return None
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def write_ready_sidecar(domain_id: str, payload: dict, path: Path | None = None) -> Path:
    """Write the prepare sidecar; returns the path written."""
    require_yaml()
    target = path or ready_sidecar_path(domain_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return target


def resolve_prepared_halo_dataset(domain_id: str, path: Path | None = None) -> list | None:
    """Hub dataset list from the prepare sidecar, or None when missing/empty."""
    side = load_ready_sidecar(domain_id, path=path)
    if not side:
        return None
    refs = as_list(side.get("halo_dataset"))
    return refs or None


def load_benchmarks(path: Path | None = None) -> dict:
    """Catalog benchmark id -> ``hub/benchmarks.yaml`` row (lm-eval task, headline metric)."""
    require_yaml()
    data = yaml.safe_load((path or BENCHMARKS_PATH).read_text(encoding="utf-8")) or {}
    return data.get("benchmarks") or {}


def as_list(val: object) -> list:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    return [val]


def halo_snippet(train: dict | None) -> object | None:
    if not train:
        return None
    return train.get("halo_dataset")


def resolve_domain_halo_dataset(catalog: dict, domain_id: str) -> list:
    """Build Halo dataset: list from domain.halo_dataset or include_in_halo refs.

    Never emits ``mix_weight_intent`` / legacy ``weight`` as Halo ``dataset_ratio``.
    Halo ``dataset_ratio`` is the fraction of each source to *keep*, not a mix weight.
    """
    domains = catalog.get("domains") or {}
    if domain_id not in domains:
        return []
    dom = domains[domain_id]
    if dom.get("halo_dataset") is not None:
        return as_list(dom.get("halo_dataset"))
    by_id = {e["id"]: e for e in catalog.get("entries") or [] if e.get("id")}
    out: list = []
    for src in dom.get("train_sources") or []:
        if not src.get("include_in_halo", True):
            continue
        if "dataset_ratio" in src:
            raise ValueError(
                f"domain {domain_id!r} train_sources must not set dataset_ratio "
                f"(Halo keep-fraction). Use mix_weight_intent for documentation only."
            )
        ent = by_id.get(src.get("ref"))
        if not ent or not ent.get("halo_ready"):
            continue
        out.extend(as_list(halo_snippet(ent.get("train"))))
    return out


def domain_trace_entries(catalog: dict, domain_id: str) -> list[dict]:
    """Catalog entries a domain's ``trace_sources`` name, in order.

    Raises ValueError on an unknown domain, a ref no entry carries, an entry whose
    ``train.format`` is not in ``TRACE_FORMATS``, whose ``train_policy`` is not ``ok``, or
    that names no ``train.halo_dataset``.
    """
    domains = catalog.get("domains") or {}
    if domain_id not in domains:
        raise ValueError(f"unknown catalog domain {domain_id!r} (have: {', '.join(sorted(domains))})")
    by_id = {e["id"]: e for e in catalog.get("entries") or [] if e.get("id")}
    out: list[dict] = []
    for row in domains[domain_id].get("trace_sources") or []:
        ref = row.get("ref")
        ent = by_id.get(ref)
        if ent is None:
            raise ValueError(f"domain {domain_id!r} trace_sources ref {ref!r} has no catalog entry")
        train = ent.get("train") or {}
        if train.get("format") not in TRACE_FORMATS:
            raise ValueError(
                f"trace source {ref!r} has train.format {train.get('format')!r}; expected one of {TRACE_FORMATS}"
            )
        if train.get("train_policy") != "ok":
            raise ValueError(f"trace source {ref!r} has train_policy {train.get('train_policy')!r}; need 'ok'")
        if not as_list(train.get("halo_dataset")):
            raise ValueError(f"trace source {ref!r} names no train.halo_dataset")
        out.append(ent)
    return out


def trace_dataset_status(entry: dict) -> list[tuple[str, int]]:
    """(checkout-relative path, row count) of each converted trace JSONL; 0 when missing."""
    out: list[tuple[str, int]] = []
    for rel in as_list((entry.get("train") or {}).get("halo_dataset")):
        path = REPO_ROOT / rel
        rows = 0
        if path.is_file():
            with path.open("rb") as handle:
                rows = sum(1 for line in handle if line.strip())
        out.append((rel, rows))
    return out


def resolve_domain_trace_dataset(catalog: dict, domain_id: str) -> list[str]:
    """Converted trace JSONLs for a domain's ``trace_sources``, as checkout-relative paths.

    Raises ValueError as ``domain_trace_entries`` does, on a domain with no trace sources, and
    on a missing or empty JSONL (with the convert command that builds it).
    """
    entries = domain_trace_entries(catalog, domain_id)
    if not entries:
        raise ValueError(f"domain {domain_id!r} lists no trace_sources")
    out: list[str] = []
    for ent in entries:
        for rel, rows in trace_dataset_status(ent):
            if not rows:
                raise ValueError(
                    f"trace source {ent['id']!r}: {rel} is missing or empty; "
                    f"run: uv run --group local python datasets/convert.py --entry {ent['id']} -n <N>"
                )
            out.append(rel)
    return out


def domain_eval_benchmarks(catalog: dict, domain_id: str) -> list[dict]:
    """Resolve domain eval_benchmarks refs to entry metadata (never for dataset:).

    Raises ValueError on an unknown domain or a ref no catalog entry carries.
    """
    domains = catalog.get("domains") or {}
    if domain_id not in domains:
        raise ValueError(f"unknown catalog domain {domain_id!r} (have: {', '.join(sorted(domains))})")
    by_id = {e["id"]: e for e in catalog.get("entries") or [] if e.get("id")}
    out: list[dict] = []
    for row in domains[domain_id].get("eval_benchmarks") or []:
        ref = row.get("ref")
        if ref not in by_id:
            raise ValueError(f"domain {domain_id!r} eval_benchmarks ref {ref!r} has no catalog entry")
        ent = by_id[ref]
        out.append(
            {
                "ref": ref,
                "role": row.get("role"),
                "eval": ent.get("eval"),
                "train_policy": "never",
            }
        )
    return out


def lm_eval_tasks(
    eval_benchmarks: list[dict], benchmarks: dict, roles: tuple[str, ...] = ()
) -> tuple[list[str], list[str]]:
    """lm-eval task names for ``domain_eval_benchmarks`` rows, and one reason per benchmark skipped.

    ``roles`` keeps only rows whose domain role is listed; empty keeps every role but
    ``stretch``, which runs only when requested (judged or frontier evals). A benchmark is
    skipped when its tool is not lm-eval and ``benchmarks`` maps it to no task.
    """
    tasks: list[str] = []
    skipped: list[str] = []
    for row in eval_benchmarks:
        if row.get("role") not in roles if roles else row.get("role") == "stretch":
            continue
        for ev in row.get("eval") or []:
            bid = ev.get("benchmark")
            spec = benchmarks.get(bid) or {}
            task = spec.get("task", bid) if spec else bid
            if not task or (ev.get("tool") != "lm-eval" and not spec.get("task")):
                skipped.append(f"{bid}: tool={ev.get('tool')} (no lm-eval task)")
                continue
            if task not in tasks:
                tasks.append(task)
    return tasks, skipped


def judged_tasks(task_names: list[str], benchmarks: dict) -> list[str]:
    """The task names among ``task_names`` that ``benchmarks`` marks ``judge: true``."""
    by_task = {spec.get("task", key): spec for key, spec in benchmarks.items()}
    return [t for t in task_names if (by_task.get(t) or {}).get("judge")]
