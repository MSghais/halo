"""Seed / sidecar meta contract shared by template and grounded synth modes."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from posttrain.synth.check import parse_leading_number

TAXONOMY_PATH = Path(__file__).resolve().parent / "taxonomy.yaml"
# Each domain package may add ``domains/<name>/taxonomy.yaml``: more domains and aliases.
DOMAINS_DIR = Path(__file__).resolve().parent / "domains"
META_KEYS = (
    "domain",
    "mode",
    "topic",
    "subtopic",
    "task_type",
    "difficulty",
    "difficulty_seed",
    "difficulty_student",
    "answer_type",
    "language",
    "persona",
)

_DIFFICULTY_RANK = {"easy": 0, "medium": 1, "hard": 2}

_TAXONOMY: dict[str, Any] | None = None


def _canonical_domain(domain: str, taxonomy: Mapping[str, Any]) -> str:
    # Spoken name → taxonomy id (``aliases``). Spec lookup only; the CLI domain string is unchanged.
    return (taxonomy.get("aliases") or {}).get(domain, domain)


def _merge_fragment(data: dict[str, Any], fragment: Mapping[str, Any], origin: Path) -> None:
    for key in ("domains", "aliases"):
        target = data.setdefault(key, {})
        for name, value in (fragment.get(key) or {}).items():
            if name in target:
                raise ValueError(f"{origin}: {key[:-1]} {name!r} is already defined elsewhere in the taxonomy")
            target[name] = value


def load_taxonomy(path: Path = TAXONOMY_PATH) -> dict[str, Any]:
    """The taxonomy at ``path``; the default one also merges every domain package's fragment.
    Raises ValueError when a fragment redefines a domain or alias."""
    global _TAXONOMY
    if _TAXONOMY is not None and path == TAXONOMY_PATH:
        return _TAXONOMY
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if path == TAXONOMY_PATH:
        for fragment_path in sorted(DOMAINS_DIR.glob("*/taxonomy.yaml")):
            _merge_fragment(data, yaml.safe_load(fragment_path.read_text(encoding="utf-8")) or {}, fragment_path)
        _TAXONOMY = data
    return data


def domain_spec(domain: str, *, taxonomy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    tax = taxonomy or load_taxonomy()
    domains = tax.get("domains") or {}
    spec = domains.get(_canonical_domain(domain, tax))
    if not isinstance(spec, dict):
        return {
            "language": "en",
            "mode": "template",
            "default_topic": domain,
            "default_task_type": "worked_solution",
            "default_answer_type": "short_text",
            "topics": [domain],
        }
    return dict(spec)


_TEMPLATE_SOURCE_REQUIRED = (
    "dataset",
    "split",
    "question_field",
    "source_license",
)

_EVAL_SPLIT_TOKENS = frozenset({"test", "eval", "evaluation", "validation", "valid"})


def template_domains(*, taxonomy: Mapping[str, Any] | None = None) -> list[str]:
    """Domain ids that declare a ``template_source`` default."""
    tax = taxonomy or load_taxonomy()
    out: list[str] = []
    for name, spec in (tax.get("domains") or {}).items():
        if isinstance(spec, dict) and isinstance(spec.get("template_source"), dict):
            out.append(str(name))
    return sorted(out)


def resolve_template_source(
    domain: str, *, taxonomy: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Hub Q/A defaults for ``synth template --domain …`` when ``--dataset`` is omitted."""
    tax = taxonomy or load_taxonomy()
    domain = _canonical_domain(domain, tax)
    domains = tax.get("domains") or {}
    if domain not in domains:
        known = ", ".join(template_domains(taxonomy=tax)) or "(none)"
        raise ValueError(
            f"unknown synth domain {domain!r}; template defaults exist for: {known}"
        )
    spec = domain_spec(domain, taxonomy=tax)
    mode = str(spec.get("mode") or "")
    raw = spec.get("template_source")
    if not isinstance(raw, dict) or not raw:
        if mode == "grounded":
            raise ValueError(
                f"domain {domain!r} is grounded-only; use `synth grounded` "
                f"(template defaults: {', '.join(template_domains(taxonomy=tax)) or 'none'})"
            )
        raise ValueError(
            f"domain {domain!r} has no taxonomy template_source; "
            f"pass --dataset or pick one of: {', '.join(template_domains(taxonomy=tax)) or 'none'}"
        )
    missing = [k for k in _TEMPLATE_SOURCE_REQUIRED if not str(raw.get(k) or "").strip()]
    answer_field = str(raw.get("answer_field") or "").strip()
    if not answer_field and not raw.get("allow_empty_gold"):
        missing.append("answer_field")
    if missing:
        raise ValueError(
            f"domain {domain!r} template_source missing required keys: {missing}"
        )
    split = str(raw["split"])
    split_tokens = set(split.casefold().replace("-", "_").split("_"))
    if _EVAL_SPLIT_TOKENS & split_tokens:
        raise ValueError(
            f"domain {domain!r} template_source split {split!r} looks like an eval split"
        )
    category_field = raw.get("category_field")
    category = raw.get("category")
    if category is not None and not category_field:
        raise ValueError(
            f"domain {domain!r} template_source sets category without category_field"
        )
    question_from = str(raw.get("question_from") or "").strip() or None
    if question_from not in (None, "harbor_bundle"):
        raise ValueError(
            f"domain {domain!r} template_source question_from {question_from!r} "
            "is not harbor_bundle"
        )
    return {
        "dataset": str(raw["dataset"]),
        "config": raw.get("config"),
        "split": split,
        "revision": raw.get("revision"),
        "question_field": str(raw["question_field"]),
        "answer_field": answer_field or None,
        "category_field": str(category_field) if category_field else None,
        "category": str(category) if category is not None else None,
        "source_license": str(raw["source_license"]),
        "row_license_field": (
            str(raw["row_license_field"]) if raw.get("row_license_field") else None
        ),
        "train_rows_only": bool(raw.get("train_rows_only")),
        "question_from": question_from,
    }


def guess_answer_type(gold: str) -> str:
    if parse_leading_number(gold) is not None:
        return "numeric"
    text = (gold or "").strip()
    if not text:
        return "short_text"
    if len(text) <= 80 and "\n" not in text:
        return "short_text"
    return "free"


def guess_difficulty(*, question: str, gold: str) -> str:
    """Cheap seed/teacher-prior difficulty from length and answer shape (not student pass-rate).

    Stored as both ``difficulty`` (legacy) and ``difficulty_seed``. Student learning-signal
    difficulty lives in ``difficulty_student`` / ``check.student`` after pass@k scoring.
    """
    q = question or ""
    g = gold or ""
    score = 0
    if len(q) > 400:
        score += 1
    if len(q) > 900:
        score += 1
    if parse_leading_number(g) is not None:
        if "e" in g.lower() or "×" in g or "10^" in g or "times" in g.lower():
            score += 1
        if abs(parse_leading_number(g) or 0) >= 1e6:
            score += 1
    if q.count("\n") >= 4:
        score += 1
    if score <= 1:
        return "easy"
    if score <= 3:
        return "medium"
    return "hard"


def match_topic(text: str, topics: list[str], *, default: str) -> str:
    lowered = (text or "").casefold()
    for topic in topics:
        if topic and topic.casefold() in lowered:
            return topic
    return default


def build_meta(
    *,
    domain: str,
    mode: str,
    question: str = "",
    gold: str = "",
    label_type: str | None = None,
    persona: str | None = None,
    topic: str | None = None,
    subtopic: str | None = None,
    task_type: str | None = None,
    difficulty: str | None = None,
    answer_type: str | None = None,
    language: str | None = None,
    extra: Mapping[str, Any] | None = None,
    taxonomy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fill domain-agnostic meta for a seed or sidecar row."""
    spec = domain_spec(domain, taxonomy=taxonomy)
    topics = list(spec.get("topics") or [domain])
    default_topic = str(spec.get("default_topic") or domain)
    resolved_topic = topic or match_topic(question or (extra or {}).get("section_title", ""), topics, default=default_topic)

    resolved_task = task_type
    if not resolved_task and label_type:
        mapping = spec.get("label_task_types") or {}
        resolved_task = mapping.get(label_type) or (
            "open_book_qa" if mode == "grounded" else "worked_solution"
        )
    if not resolved_task:
        resolved_task = str(spec.get("default_task_type") or "worked_solution")

    resolved_answer = answer_type
    if not resolved_answer:
        if mode == "grounded" and label_type == "answer":
            resolved_answer = "span"
        elif mode == "grounded":
            resolved_answer = "short_text"
        else:
            resolved_answer = guess_answer_type(gold) if gold else str(
                spec.get("default_answer_type") or "short_text"
            )

    resolved_diff = difficulty or (
        guess_difficulty(question=question, gold=gold) if (question or gold) else "medium"
    )
    if resolved_diff not in _DIFFICULTY_RANK:
        resolved_diff = "medium"

    meta: dict[str, Any] = {
        "domain": domain,
        "mode": mode,
        "topic": resolved_topic,
        "task_type": resolved_task,
        "difficulty": resolved_diff,
        "difficulty_seed": resolved_diff,
        "answer_type": resolved_answer,
        "language": language or str(spec.get("language") or "en"),
    }
    if subtopic:
        meta["subtopic"] = subtopic
    if persona:
        meta["persona"] = persona
    if extra:
        for key, value in extra.items():
            if key in META_KEYS or key in {"source_note"}:
                continue
            if value not in (None, ""):
                meta[key] = value
    return meta


def stamp_seed_meta(seed: dict[str, Any], *, domain: str, mode: str) -> dict[str, Any]:
    """Return a copy of ``seed`` with a filled ``meta`` object (idempotent if already rich)."""
    out = dict(seed)
    existing = out.get("meta") if isinstance(out.get("meta"), dict) else {}
    meta = build_meta(
        domain=domain,
        mode=mode,
        question=str(out.get("question") or ""),
        gold=str(out.get("gold") or out.get("support_span") or ""),
        label_type=out.get("label_type"),
        persona=out.get("persona"),
        topic=existing.get("topic") or out.get("topic"),
        subtopic=existing.get("subtopic") or out.get("subtopic"),
        task_type=existing.get("task_type") or out.get("task_type"),
        difficulty=existing.get("difficulty") or out.get("difficulty"),
        answer_type=existing.get("answer_type") or out.get("answer_type"),
        language=existing.get("language") or out.get("language"),
        extra={"section_title": (out.get("source") or {}).get("section") or out.get("section_title") or ""},
    )
    # Seed-provided meta wins on explicit keys.
    for key, value in existing.items():
        if value not in (None, ""):
            meta[key] = value
    # Keep difficulty_seed aligned with the seed heuristic unless explicitly set.
    if meta.get("difficulty_seed") in (None, "") and meta.get("difficulty") not in (None, ""):
        meta["difficulty_seed"] = meta["difficulty"]
    out["meta"] = meta
    return out


def flatten_meta_for_sidecar(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Sidecar keeps both nested ``meta`` and top-level copies export.py already reads."""
    side: dict[str, Any] = {"meta": dict(meta)}
    for key in META_KEYS:
        if key in meta and meta[key] not in (None, ""):
            side[key] = meta[key]
    # Always expose difficulty_seed when difficulty is present (back-compat rows).
    if "difficulty_seed" not in side and side.get("difficulty") not in (None, ""):
        side["difficulty_seed"] = side["difficulty"]
        nested = dict(side["meta"])
        nested.setdefault("difficulty_seed", side["difficulty"])
        side["meta"] = nested
    return side
