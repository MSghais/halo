"""Coverage-driven web seeds for grounded synth domains."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from posttrain.datasets.fr_regulated.build_examples import ABSENT_TOPICS, PERSONAS, parse_sections
from posttrain.datasets.prepare import require_publishable_license
from posttrain.synth.meta import domain_spec, load_taxonomy, stamp_seed_meta
from posttrain.websearch.sanitize import sanitize_markdown
from posttrain.websearch.types import Page

# Amounts that make two pages look like they disagree on a numeric fact.
_AMOUNT_RE = re.compile(
    r"(?i)(?:\d[\d\s.,]*\s*(?:€|eur|euros?|%)|\bart(?:icle)?\.?\s*\d+)"
)


def coverage_counts(sidecar_paths: Sequence[Path | str]) -> Counter[tuple[str, str]]:
    """Kept rows keyed by ``(topic, difficulty)`` across existing sidecar files."""
    counts: Counter[tuple[str, str]] = Counter()
    for raw_path in sidecar_paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict) or not row.get("kept"):
                    continue
                meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
                topic = str(meta.get("topic") or row.get("topic") or "")
                difficulty = str(meta.get("difficulty") or row.get("difficulty") or "medium")
                if topic:
                    counts[(topic, difficulty)] += 1
    return counts


def web_block(domain: str, *, taxonomy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The ``web`` block for a grounded domain, or ``{}`` when missing."""
    spec = domain_spec(domain, taxonomy=taxonomy)
    block = spec.get("web")
    return dict(block) if isinstance(block, dict) else {}


def require_grounded_web(domain: str, *, taxonomy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Raise when ``domain`` is not grounded or has no ``web`` block."""
    tax = taxonomy or load_taxonomy()
    spec = domain_spec(domain, taxonomy=tax)
    mode = str(spec.get("mode") or "template")
    if mode != "grounded":
        raise ValueError(
            f"web coverage requires a grounded domain; {domain!r} has mode {mode!r}"
        )
    block = web_block(domain, taxonomy=tax)
    if not block:
        raise ValueError(f"domain {domain!r} has no taxonomy web block")
    return block


def build_query(topic_query: str, suffix: str) -> str:
    """Join a topic source query with a difficulty suffix."""
    base = (topic_query or "").strip()
    extra = (suffix or "").strip()
    if not extra:
        return base
    if not base:
        return extra
    return f"{base} {extra}"


def plan_leaves(
    domain: str,
    counts: Mapping[tuple[str, str], int],
    n: int,
    *,
    taxonomy: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Order taxonomy leaves by coverage deficit; return up to ``n`` planned leaves."""
    if n <= 0:
        return []
    tax = taxonomy or load_taxonomy()
    spec = domain_spec(domain, taxonomy=tax)
    block = require_grounded_web(domain, taxonomy=tax)
    topics = list(spec.get("topics") or [])
    topic_queries = dict(block.get("topics") or {})
    suffixes = dict(block.get("difficulty_suffix") or {})
    difficulties = list((tax.get("difficulties") or ["easy", "medium", "hard"]))
    caps = dict(spec.get("caps") or {})
    per_topic = int(caps.get("per_topic") or 40)
    per_difficulty = int(caps.get("per_difficulty") or 60)

    leaf_counts: Counter[tuple[str, str]] = Counter(
        {(t, d): int(c) for (t, d), c in counts.items()}
    )
    topic_totals: Counter[str] = Counter()
    difficulty_totals: Counter[str] = Counter()
    for (topic, difficulty), count in leaf_counts.items():
        topic_totals[topic] += count
        difficulty_totals[difficulty] += count

    def _deficit(topic: str, difficulty: str) -> int:
        have = leaf_counts[(topic, difficulty)]
        topic_room = max(0, per_topic - topic_totals[topic])
        diff_room = max(0, per_difficulty - difficulty_totals[difficulty])
        leaf_room = max(0, per_topic - have)
        return min(topic_room, diff_room, leaf_room)

    planned: list[dict[str, Any]] = []
    used: set[tuple[str, str]] = set()
    while len(planned) < n:
        best_key: tuple[int, int, int, int] | None = None
        best_leaf: tuple[str, str, int] | None = None
        for topic in topics:
            for difficulty in difficulties:
                key = (topic, difficulty)
                if key in used:
                    continue
                deficit = _deficit(topic, difficulty)
                if deficit <= 0:
                    continue
                have = leaf_counts[key]
                topic_i = topics.index(topic) if topic in topics else 99
                diff_i = difficulties.index(difficulty) if difficulty in difficulties else 99
                # Larger deficit, lower have, earlier topic, easier difficulty.
                sort_key = (deficit, -have, -topic_i, -diff_i)
                if best_key is None or sort_key > best_key:
                    best_key = sort_key
                    best_leaf = (topic, difficulty, deficit)
        if best_leaf is None:
            break
        topic, difficulty, deficit_v = best_leaf
        used.add((topic, difficulty))
        topic_q = str(topic_queries.get(topic) or topic)
        planned.append(
            {
                "topic": topic,
                "difficulty": difficulty,
                "topic_query": topic_q,
                "suffix": str(suffixes.get(difficulty) or ""),
                "query": build_query(topic_q, str(suffixes.get(difficulty) or "")),
                "deficit": deficit_v,
            }
        )
        # Pretend the planned leaf is covered so the next pick diversifies.
        leaf_counts[(topic, difficulty)] += 1
        topic_totals[topic] += 1
        difficulty_totals[difficulty] += 1

    # If every leaf is at cap, still plan the emptiest so a fresh run can proceed.
    if not planned:
        emptiest = sorted(
            ((leaf_counts[(t, d)], t, d) for t in topics for d in difficulties),
            key=lambda row: (row[0], topics.index(row[1]) if row[1] in topics else 99, difficulties.index(row[2]) if row[2] in difficulties else 99),
        )
        for _have, topic, difficulty in emptiest[:n]:
            topic_q = str(topic_queries.get(topic) or topic)
            planned.append(
                {
                    "topic": topic,
                    "difficulty": difficulty,
                    "topic_query": topic_q,
                    "suffix": str(suffixes.get(difficulty) or ""),
                    "query": build_query(topic_q, str(suffixes.get(difficulty) or "")),
                    "deficit": 0,
                }
            )
    return planned[:n]


def _amounts(text: str) -> frozenset[str]:
    return frozenset(m.group(0).casefold().replace(" ", "") for m in _AMOUNT_RE.finditer(text or ""))


def pages_conflict(pages: Sequence[Page]) -> bool:
    """True when the top two pages both state amounts and those sets are disjoint."""
    usable = [p for p in pages if p.allowed and (p.markdown or "").strip()]
    if len(usable) < 2:
        return False
    a = _amounts(usable[0].markdown)
    b = _amounts(usable[1].markdown)
    return bool(a and b and a.isdisjoint(b))


def _topic_passage(text: str, topic: str, *, limit: int = 800) -> str:
    body = (text or "").strip()
    if not body:
        return ""
    needle = (topic or "").casefold()
    lowered = body.casefold()
    idx = lowered.find(needle) if needle else -1
    if idx < 0:
        return body[:limit]
    start = max(0, idx - 120)
    return body[start : start + limit].strip()


def _stem_question(
    templates: Mapping[str, Any],
    *,
    domain: str,
    label_type: str,
    citation_id: str,
    topic: str,
    persona: str,
    seq: int,
) -> str:
    stems = templates.get(label_type) or [f"Question sur {topic} ({citation_id})"]
    stem = stems[seq % len(stems)]
    absent = ABSENT_TOPICS.get(domain) or "un sujet hors extrait"
    return (
        stem.replace("{citation_id}", citation_id)
        .replace("{topic}", topic)
        .replace("{persona}", persona)
        .replace("{topic_absent}", absent)
    )


def _page_to_seed(
    *,
    domain: str,
    page: Page,
    leaf: Mapping[str, Any],
    label_type: str,
    index: int,
    templates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    topic = str(leaf.get("topic") or "general")
    difficulty = str(leaf.get("difficulty") or "medium")
    query = str(leaf.get("query") or "")
    body = sanitize_markdown(page.markdown or "")
    cid = f"WEB-{index + 1}"
    if label_type == "abstain":
        passage = _topic_passage(body, topic) or body[:400] or "(aucun extrait utilisable)"
        excerpt = f"## {cid} — {page.title or 'page'}\n\n{passage}"
        support = ""
        personas = PERSONAS.get(domain) or ["agent"]
        persona = personas[0]
        question = None
        if templates is not None:
            question = _stem_question(
                templates,
                domain=domain,
                label_type="abstain",
                citation_id=cid,
                topic=topic,
                persona=persona,
                seq=index,
            )
    else:
        excerpt = f"## {cid} — {page.title or 'page'}\n\n{body}"
        sections = parse_sections(excerpt)
        support = sections[0]["span"] if sections else body.split("\n\n")[0][:400]
        persona = (PERSONAS.get(domain) or ["agent"])[0]
        question = None

    seed = stamp_seed_meta(
        {
            "id": f"{domain[:3]}-web-{topic[:8]}-{difficulty[:1]}-{index:04d}",
            "domain": domain,
            "doc_id": f"web_{index}",
            "label_type": label_type,
            "persona": persona,
            "citation_id": cid,
            "support_span": support,
            "excerpt": excerpt,
            "question": question,
            "topic": topic,
            "section_title": page.title or topic,
            "source": {
                "url": page.url,
                "license": _seed_license(page),
                "sha256": page.sha256,
                "fetched_at": page.fetched_at,
                "query": query,
                "leaf": {"topic": topic, "difficulty": difficulty},
            },
        },
        domain=domain,
        mode="grounded",
    )
    seed["meta"]["topic"] = topic
    seed["meta"]["difficulty"] = difficulty
    return seed


def _seed_license(page: Page) -> str | None:
    """Publishable licence label, or None when missing / non-commercial (abstain fallback)."""
    try:
        return require_publishable_license(page.url or "web-page", page.license)
    except ValueError:
        return None


def _publishable_pages(pages: Sequence[Page]) -> list[Page]:
    """Allowlisted pages whose licence label passes require_publishable_license."""
    out: list[Page] = []
    for page in pages:
        if not page.allowed or not (sanitize_markdown(page.markdown or "")).strip():
            continue
        if _seed_license(page) is None:
            continue
        out.append(page)
    return out


def classify_leaf_pages(
    pages: Sequence[Page],
    *,
    domain: str,
    leaf: Mapping[str, Any],
    index_base: int = 0,
    templates: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Turn fetched pages for one leaf into answer or abstain seeds."""
    usable = _publishable_pages(pages)
    if not usable or pages_conflict(pages):
        # Thin or conflicting evidence → one abstain seed (use best available page text).
        page = usable[0] if usable else (
            pages[0]
            if pages
            else Page(
                url="",
                title=str(leaf.get("topic") or "page"),
                markdown="",
                backend="none",
                fetched_at="",
                sha256="",
                license=None,
                allowed=False,
            )
        )
        return [
            _page_to_seed(
                domain=domain,
                page=page,
                leaf=leaf,
                label_type="abstain",
                index=index_base,
                templates=templates,
            )
        ]
    # One seed per leaf: the best allowlisted page (search order).
    return [
        _page_to_seed(
            domain=domain,
            page=usable[0],
            leaf=leaf,
            label_type="answer",
            index=index_base,
            templates=templates,
        )
    ]


def web_seeds_for_leaves(
    *,
    domain: str,
    leaves: Sequence[Mapping[str, Any]],
    max_pages: int,
    search_client: Any,
    templates: Mapping[str, Any] | None = None,
    taxonomy: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Search once per planned leaf and build grounded seeds."""
    block = require_grounded_web(domain, taxonomy=taxonomy)
    domains = list(block.get("domains") or [])
    seeds: list[dict[str, Any]] = []
    for leaf_i, leaf in enumerate(leaves):
        query = str(leaf.get("query") or "")
        pages = search_client.search_pages(
            query, max_results=max_pages, domains=domains or None
        )
        seeds.extend(
            classify_leaf_pages(
                pages,
                domain=domain,
                leaf=leaf,
                index_base=leaf_i * max(1, max_pages),
                templates=templates,
            )
        )
    return seeds

