"""Shared catalog load / resolve helpers for Halo competition datasets.

Used by ``list_catalog.py`` and ``scripts/compose_config.py``.
"""

from __future__ import annotations

from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

CATALOG_PATH = Path(__file__).resolve().parent / "catalog.yaml"


def require_yaml() -> None:
    if yaml is None:
        raise SystemExit("PyYAML required: pip install pyyaml")


def load_catalog(path: Path | None = None) -> dict:
    require_yaml()
    target = path or CATALOG_PATH
    return yaml.safe_load(target.read_text(encoding="utf-8"))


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


def domain_eval_benchmarks(catalog: dict, domain_id: str) -> list[dict]:
    """Resolve domain eval_benchmarks refs to entry metadata (never for dataset:)."""
    domains = catalog.get("domains") or {}
    if domain_id not in domains:
        return []
    by_id = {e["id"]: e for e in catalog.get("entries") or [] if e.get("id")}
    out: list[dict] = []
    for row in domains[domain_id].get("eval_benchmarks") or []:
        ref = row.get("ref")
        ent = by_id.get(ref) or {}
        out.append(
            {
                "ref": ref,
                "role": row.get("role"),
                "eval": ent.get("eval"),
                "train_policy": "never",
            }
        )
    return out
