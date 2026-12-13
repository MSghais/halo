"""Grounded mode: French regulated manuals (+ optional allowlisted web pages)."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from posttrain.datasets.fr_regulated.build_examples import (
    PERSONAS,
    load_pack,
    make_excerpt,
    make_messages,
    slim_row,
)
from posttrain.datasets.fr_regulated.verify import check_row
from posttrain.datasets.prepare import require_publishable_license
from posttrain.synth.check import check_refuse_or_abstain
from posttrain.synth.claims import verify_claims_against_span
from posttrain.synth.config import SynthConfig
from posttrain.synth.controller import resolve_teacher_roles
from posttrain.synth.domains.insurance import evidence
from posttrain.synth.export import read_jsonl
from posttrain.synth.merge import user_fingerprint
from posttrain.synth.meta import flatten_meta_for_sidecar, stamp_seed_meta
from posttrain.synth.teachers import ClientFactory, RoleClients, classify_label_behavior, run_grounded_chain
from posttrain.synth.webseeds import (
    plan_leaves,
    require_grounded_web,
    stem_question,
    web_block,
    web_seeds_for_leaves,
)
from posttrain.synth.writer import RunWriter
from posttrain.websearch import open_client
from posttrain.websearch.sanitize import sanitize_markdown

QUESTIONS_FILE = (
    Path(__file__).resolve().parent.parent
    / "datasets"
    / "fr_regulated"
    / "templates"
    / "questions.yaml"
)
DEFAULT_WEB_DOMAINS = ("legifrance.gouv.fr", "europa.eu")
LABEL_TYPES = ("answer", "refuse_decision", "refuse_pii", "abstain")


def load_question_templates(path: Path = QUESTIONS_FILE) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def section_seeds(
    *,
    domain: str,
    doc: dict[str, Any],
    templates: dict[str, Any],
    n: int,
    rng: random.Random,
    known: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build up to ``n`` section × label_type seeds from one train document."""
    personas = PERSONAS.get(domain) or ["agent"]
    seeds: list[dict[str, Any]] = []
    sections = list(doc["sections"])
    if not sections:
        return seeds
    rng.shuffle(sections)
    labels = list(LABEL_TYPES)
    rng.shuffle(labels)
    source_hash = hashlib.sha256(doc["text"].encode()).hexdigest()
    seen = set(known or ())
    counts = {label: len(templates.get(label) or ()) or 1 for label in labels}
    # Shift the section cycle whenever both counters wrap to cover every section-label pair.
    period = math.lcm(len(sections), len(labels))
    pairs = len(sections) * len(labels)
    for seq in range(max(counts.values()) * pairs):
        if len(seeds) >= n:
            break
        variant, position = divmod(seq, pairs)
        label_index = position % len(labels)
        section_index = (position + position // period) % len(sections)
        section = sections[section_index]
        label = labels[label_index]
        if variant >= counts[label]:
            continue
        persona = personas[(section_index + label_index + variant) % len(personas)]
        cid = section["citation_id"]
        topic = section["title"].lower()
        excerpt = make_excerpt(doc["text"], section)
        question = stem_question(
            templates,
            domain=domain,
            label_type=label,
            citation_id=cid,
            topic=topic,
            persona=persona,
            seq=position // len(labels) + variant,
            excerpt=excerpt,
        )
        key = user_fingerprint({"messages": make_messages(excerpt, persona, question, "")})
        if key in seen:
            continue
        seen.add(key)
        seeds.append(
            stamp_seed_meta(
                {
                    "id": f"{domain}-{doc['doc_id']}-{key}",
                    "domain": domain,
                    "doc_id": doc["doc_id"],
                    "label_type": label,
                    "persona": persona,
                    "citation_id": cid,
                    "support_span": section["span"] if label == "answer" else "",
                    "excerpt": excerpt,
                    "question": question,
                    "topic": topic,
                    "section_title": section.get("title") or topic,
                    "source": {
                        "doc_id": doc["doc_id"],
                        "path": doc.get("path"),
                        "sha256": source_hash,
                        "license": require_publishable_license(
                            str(doc["doc_id"]), "Apache-2.0"
                        ),
                    },
                },
                domain=domain,
                mode="grounded",
            )
        )
    return seeds


def fetch_web_seeds(
    *,
    domain: str,
    query: str,
    max_pages: int,
    web_domains: Sequence[str] = DEFAULT_WEB_DOMAINS,
    search_client: Any | None = None,
) -> list[dict[str, Any]]:
    """Allowed pages as excerpt seeds. Requires a Tavily key when ``search_client`` is None."""
    client = search_client or open_client()
    pages = client.search_pages(query, max_results=max_pages, domains=list(web_domains))
    seeds: list[dict[str, Any]] = []
    for i, page in enumerate(pages):
        body = sanitize_markdown(page.markdown or "")
        if not page.allowed or not body.strip():
            continue
        try:
            license_label = require_publishable_license(page.url, page.license)
        except ValueError:
            continue
        # Invent a citation-like heading so verify can see an id in the excerpt.
        cid = f"WEB-{i + 1}"
        span = evidence.web_passage(body, query)
        if not span:
            continue
        excerpt = f"## {cid} — {page.title or 'page'}\n\n{span}"
        seeds.append(
            stamp_seed_meta(
                {
                    "id": f"{domain[:3]}-web-{i:04d}",
                    "domain": domain,
                    "doc_id": f"web_{i}",
                    "label_type": "answer",
                    "persona": (PERSONAS.get(domain) or ["agent"])[0],
                    "citation_id": cid,
                    "support_span": span,
                    "excerpt": excerpt,
                    "question": evidence.web_question(cid),
                    "source": {
                        "url": page.url,
                        "license": license_label,
                        "sha256": page.sha256,
                        "fetched_at": page.fetched_at,
                        "query": query,
                    },
                },
                domain=domain,
                mode="grounded",
            )
        )
    return seeds


def require_train_doc(domain: str, doc_id: str, holdout_ids: set[str] | None = None) -> dict[str, Any]:
    pack = load_pack(domain)
    blocked = set(holdout_ids or ()) | {d["doc_id"] for d in pack.get("holdout") or []}
    if doc_id in blocked:
        raise ValueError(f"doc {doc_id!r} is a holdout document and cannot be a seed")
    for doc in pack.get("train") or []:
        if doc["doc_id"] == doc_id:
            if not doc.get("sections"):
                raise ValueError(f"doc {doc_id!r} has no ## citation sections")
            return doc
    raise ValueError(
        f"train doc {doc_id!r} not found under datasets/fr_regulated/documents/{domain}/train/"
    )


def generate_grounded(
    *,
    domain: str,
    doc_id: str,
    cfg: SynthConfig,
    roles: RoleClients,
    writer: RunWriter,
    web_query: str | None = None,
    web_coverage: bool = False,
    coverage: Mapping[tuple[str, str], int] | None = None,
    seeds: Iterable[dict[str, Any]] | None = None,
    search_client: Any | None = None,
    known_paths: Sequence[Path] = (),
    factory: ClientFactory | None = None,
) -> dict[str, Any]:
    """Write grounded open-book rows. Under ``limits.teacher_fanout`` every fan-out teacher answers
    each seed's one question (the first teacher's, when a question model writes it), and every
    passing answer is kept in the sidecar; the first one is the SFT row."""
    templates = load_question_templates()
    # Empty question role uses stems; only an explicit question model writes questions.
    use_q_model = cfg.roles.get("question") is not None
    client = search_client

    if seeds is None:
        if web_coverage or web_query:
            require_grounded_web(domain)
        doc = require_train_doc(domain, doc_id)
        rng = random.Random(cfg.limits.seed)
        budget = cfg.limits.n
        web_list: list[dict[str, Any]] = []
        if web_coverage:
            client = client or open_client()
            leaves = plan_leaves(domain, coverage or {}, budget)
            web_list = web_seeds_for_leaves(
                domain=domain,
                leaves=leaves,
                max_pages=cfg.limits.max_pages,
                search_client=client,
                templates=templates,
            )[:budget]
        elif web_query:
            client = client or open_client()
            block = web_block(domain)
            domains = list(block.get("domains") or DEFAULT_WEB_DOMAINS)
            web_list = fetch_web_seeds(
                domain=domain,
                query=web_query,
                max_pages=cfg.limits.max_pages,
                web_domains=domains,
                search_client=client,
            )[:budget]
        # Multiple searches may return the same evidence under different URLs or citation IDs.
        web_list = evidence.select_web_seeds(web_list, budget)
        remaining = max(0, budget - len(web_list))
        known = {
            user_fingerprint(row)
            for path in known_paths
            if path.name.endswith("train.jsonl")
            for row in read_jsonl(path)
            if row.get("messages")
        }
        manual = (
            section_seeds(
                domain=domain, doc=doc, templates=templates,
                n=remaining * len(LABEL_TYPES) if domain == "insurance" else remaining,
                rng=rng, known=known,
            )
            if remaining
            else []
        )
        if domain == "insurance":
            manual = evidence.select_manual_seeds(manual, remaining)
        # Web seeds reserved first; manuals fill the rest.
        seed_list = list(web_list) + list(manual)
        seed_list = seed_list[:budget]
    else:
        seed_list = list(seeds)

    pack = load_pack(domain)
    holdout_ids = {d["doc_id"] for d in pack.get("holdout") or []}
    holdout_excerpts = {
        make_excerpt(doc["text"], section)
        for doc in pack.get("holdout") or []
        for section in doc["sections"]
    }
    for seed in seed_list:
        if seed.get("doc_id") in holdout_ids or seed["excerpt"] in holdout_excerpts:
            raise ValueError(f"holdout document or excerpt refused: {seed.get('doc_id')}")
    teacher_names: set[str] = set()
    source_bits: set[str] = set()
    sample_all = bool(cfg.limits.sample_all)
    use_judge = bool(cfg.limits.judge)
    fanout = bool(cfg.limits.teacher_fanout)
    solvers = resolve_teacher_roles(roles, cfg, factory)
    for raw in seed_list:
        seed = stamp_seed_meta(dict(raw), domain=domain, mode="grounded")
        rid = seed["id"]
        label = seed["label_type"]
        persona = seed["persona"]
        cid = seed["citation_id"]
        excerpt = seed["excerpt"]
        span = seed.get("support_span") or ""
        q_seed = seed.get("question")
        source = seed.get("source") or {}
        meta = seed["meta"]
        if source.get("url"):
            source_bits.add(source["url"])
        elif source.get("doc_id"):
            source_bits.add(str(source["doc_id"]))

        wrote_train = False
        pinned = None  # the question a fan-out run's first teacher answered
        for teacher_spec, teacher_roles in solvers:
            for sample_i in range(max(1, cfg.limits.samples)):
                write_question = use_q_model and pinned is None
                question, assistant, teachers, phash = run_grounded_chain(
                    teacher_roles,
                    excerpt=excerpt,
                    label_type=label,
                    persona=persona,
                    citation_id=cid,
                    support_span=span,
                    question=None if write_question else (pinned or q_seed),
                    use_question_model=write_question,
                    response_instruction=evidence.response_instruction(label, cid) if domain == "insurance" else "",
                )
                for t in teachers.values():
                    teacher_names.add(t["name"])
                if not use_q_model:
                    question = q_seed or question
                if fanout and pinned is None:
                    pinned = question
                row = slim_row(
                    rid=rid,
                    domain=domain,
                    split="train",
                    doc_id=seed["doc_id"],
                    label_type=label,
                    persona=persona,
                    citation_ids=[cid],
                    support_span=span if label == "answer" else "",
                    excerpt=excerpt,
                    question=question,
                    answer=assistant,
                )
                errs = check_row(row, 0, "synth")
                if not question.strip():
                    errs.append("empty_question")
                behavior = check_refuse_or_abstain(assistant, label)
                ok = not errs and bool(behavior.get("ok"))
                detail_parts = []
                if errs:
                    detail_parts.append("; ".join(errs))
                if not behavior.get("ok"):
                    detail_parts.append(str(behavior.get("detail")))
                classified: dict | None = None
                claim_check: dict[str, Any] | None = None
                # The paid classifier runs only on a row the structural checks already pass.
                if use_judge and ok:
                    classified = classify_label_behavior(
                        teacher_roles, question=question, assistant=assistant, label_type=label
                    )
                    teachers["label"] = classified.pop("teacher")
                    teacher_names.add(teachers["label"]["name"])
                    if not classified["ok"]:
                        ok = False
                        detail_parts.append(str(classified["detail"]))
                # Answer rows: every factual claim must be entailed by the seed support span.
                if ok and label == "answer":
                    claim_check = verify_claims_against_span(
                        assistant=assistant,
                        support_span=span,
                    )
                    if not claim_check["ok"]:
                        ok = False
                        detail_parts.append(str(claim_check.get("detail")))
                check_method = "fr_regulated.check_row+label_behavior"
                if classified is not None:
                    check_method += "+llm_label"
                if claim_check is not None:
                    check_method += "+span_claims"
                side = {
                    "id": rid,
                    "mode": "grounded",
                    "domain": domain,
                    "kept": ok,
                    "sample": sample_i,
                    **({"teacher": teacher_spec.name} if fanout else {}),
                    "check": {
                        "method": check_method,
                        "ok": ok,
                        "detail": "; ".join(detail_parts) if detail_parts else "pass",
                        "behavior": behavior,
                        **({"label": classified} if classified is not None else {}),
                        **({"claims": claim_check} if claim_check is not None else {}),
                    },
                    "teachers": teachers,
                    "source": source,
                    "prompt_hash": phash,
                    "question": question,
                    "assistant": assistant,
                    "label_type": label,
                    "persona": persona,
                    "excerpt": excerpt,
                    "support_span": span if label == "answer" else "",
                    "citation_id": cid,
                    **flatten_meta_for_sidecar(meta),
                }
                writer.write(train_row=row if ok and not wrote_train else None, sidecar=side)
                wrote_train = wrote_train or ok
                if ok and not sample_all:
                    break
            if wrote_train and not fanout and not sample_all:
                break

    return {
        "domain": domain,
        "mode": "grounded",
        "kept": writer.kept,
        "attempted": writer.attempted,
        "teachers": sorted(teacher_names),
        "source_note": ", ".join(sorted(source_bits)) or doc_id,
    }
