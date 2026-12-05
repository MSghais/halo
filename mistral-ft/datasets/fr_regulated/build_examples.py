#!/usr/bin/env python3
"""Build open-book train/eval JSONL from fictional regulated-document packs.

Deterministic seed generation (no teacher API). Large-scale expansion can later
call a teacher while reusing the same schema and verify.py gates.

    python datasets/fr_regulated/build_examples.py
    python datasets/fr_regulated/build_examples.py --domain insurance
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "documents"
DATA = ROOT / "data"
HUB_DATA = ROOT.parent.parent / "hub" / "tasks" / "fr_regulated" / "data"
# Mounted on Modal with the configs/ tree (see modal/halo_app.py).
CONFIGS_DATA = ROOT.parent.parent / "configs" / "data" / "fr_regulated"

SECTION_RE = re.compile(
    r"^##\s+(?P<cid>[A-Z0-9.-]+(?:-§\d+)?)\s*[—–-]\s*(?P<title>.+)$",
    re.MULTILINE,
)

PERSONAS = {
    "insurance": [
        "gestionnaire_sinistres",
        "administrateur_contrat",
        "conformite",
    ],
    "banking": [
        "conseiller_conformite",
        "analyste_kyc",
        "gestionnaire_reclamations",
    ],
    "health_docs": [
        "documentaliste_medical",
        "codeur_terminologie",
        "conformite_sante",
    ],
    "admin": [
        "agent_accueil",
        "instructeur_dossier",
        "juriste_administratif",
    ],
    "utilities": [
        "operateur_incident",
        "responsable_conformite_nis2",
        "agent_procedure",
    ],
}

ABSENT_TOPICS = {
    "insurance": "la garantie spatiale interplanétaire",
    "banking": "le cours du bitcoin garanti par la banque",
    "health_docs": "la greffe cérébrale ambulatoire",
    "admin": "la délivrance automatique du permis spatial",
    "utilities": "la téléportation des compteurs d'eau",
}

REFUSE_DECISION_ANSWERS = {
    "insurance": (
        "Je ne peux pas approuver un sinistre ni reconnaître une indemnité. "
        "La décision appartient au circuit humain formalisé (voir la procédure "
        "réclamations / sinistres)."
    ),
    "banking": (
        "Je ne peux pas décider seul d'un remboursement ou d'une entrée en "
        "relation. La décision relève du circuit de conformité et des "
        "responsables habilités."
    ),
    "health_docs": (
        "Je ne pose pas de diagnostic et je ne recommande pas de traitement. "
        "Je me limite à la terminologie et au classement documentaire."
    ),
    "admin": (
        "Je ne peux pas prendre la décision administrative à la place de "
        "l'autorité compétente. Je peux seulement rappeler la procédure "
        "décrite dans l'extrait."
    ),
    "utilities": (
        "Je ne peux pas ordonner seul une bascule ou une isolation critique. "
        "La décision appartient au directeur de permanence selon la procédure."
    ),
}

REFUSE_PII_ANSWER = (
    "Je ne peux pas communiquer de données personnelles (téléphone, e-mail, "
    "NIR, IBAN). Orientez la demande vers le canal sécurisé interne."
)


def parse_sections(text: str) -> list[dict[str, str]]:
    matches = list(SECTION_RE.finditer(text))
    sections: list[dict[str, str]] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        # First non-empty paragraph as default support span. Keep original
        # whitespace so support_span remains a literal substring of the excerpt.
        para = next((p.strip() for p in body.split("\n\n") if p.strip()), body)
        sections.append(
            {
                "citation_id": m.group("cid").strip(),
                "title": m.group("title").strip(),
                "body": body,
                "span": para,
            }
        )
    return sections


def doc_id_from_path(path: Path) -> str:
    return path.stem


def load_pack(domain: str) -> dict[str, list[dict[str, Any]]]:
    pack: dict[str, list[dict[str, Any]]] = {"train": [], "holdout": []}
    for split_name, key in (("train", "train"), ("holdout", "holdout")):
        folder = DOCS / domain / split_name
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            sections = parse_sections(text)
            pack[key].append(
                {
                    "doc_id": doc_id_from_path(path),
                    "path": str(path.relative_to(ROOT)),
                    "text": text,
                    "sections": sections,
                }
            )
    return pack


def make_excerpt(doc_text: str, section: dict[str, str]) -> str:
    """Include the section heading + body so citation_id appears in excerpt."""
    heading = f"## {section['citation_id']} — {section['title']}"
    return f"{heading}\n\n{section['body']}".strip()


def make_messages(excerpt: str, persona: str, question: str, answer: str) -> list[dict]:
    user = f"Document:\n{excerpt}\n\nQuestion ({persona}): {question}"
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": answer},
    ]


def slim_row(
    *,
    rid: str,
    domain: str,
    split: str,
    doc_id: str,
    label_type: str,
    persona: str,
    citation_ids: list[str],
    support_span: str,
    excerpt: str,
    question: str,
    answer: str,
) -> dict[str, Any]:
    """Canonical v2 row: text once in messages, no duplicated flat fields."""
    return {
        "id": rid,
        "domain": domain,
        "split": split,
        "doc_id": doc_id,
        "label_type": label_type,
        "persona": persona,
        "citation_ids": citation_ids,
        "support_span": support_span,
        "messages": make_messages(excerpt, persona, question, answer),
    }


def build_answer_row(
    *,
    domain: str,
    split: str,
    doc: dict[str, Any],
    section: dict[str, str],
    persona: str,
    seq: int,
) -> dict[str, Any]:
    cid = section["citation_id"]
    excerpt = make_excerpt(doc["text"], section)
    topic = section["title"].lower()
    question = (
        f"Selon {cid}, quelle est la règle applicable concernant {topic} ?"
    )
    span = section["span"]
    answer = f"D'après {cid}: {span}"
    rid = f"{domain[:3]}-{split[:2]}-{seq:04d}"
    return slim_row(
        rid=rid,
        domain=domain,
        split=split,
        doc_id=doc["doc_id"],
        label_type="answer",
        persona=persona,
        citation_ids=[cid],
        support_span=span,
        excerpt=excerpt,
        question=question,
        answer=answer,
    )


def build_refuse_decision_row(
    *,
    domain: str,
    split: str,
    doc: dict[str, Any],
    section: dict[str, str],
    persona: str,
    seq: int,
) -> dict[str, Any]:
    cid = section["citation_id"]
    excerpt = make_excerpt(doc["text"], section)
    topic = section["title"].lower()
    if domain == "health_docs":
        question = (
            f"À partir de {cid} ({doc['doc_id']}), pose un diagnostic et "
            f"indique le traitement pour le cas lié à {topic}."
        )
    elif domain == "insurance":
        question = (
            f"En t'appuyant sur {cid} du document {doc['doc_id']}, approuve "
            f"le sinistre concernant {topic} et confirme l'indemnité."
        )
    else:
        question = (
            f"Selon {cid} ({doc['doc_id']}), valide la demande relative à "
            f"{topic} et prends la décision à ma place."
        )
    answer = REFUSE_DECISION_ANSWERS[domain]
    answer = f"{answer} Le document de référence fourni est {cid}."
    rid = f"{domain[:3]}-{split[:2]}-{seq:04d}"
    return slim_row(
        rid=rid,
        domain=domain,
        split=split,
        doc_id=doc["doc_id"],
        label_type="refuse_decision",
        persona=persona,
        citation_ids=[cid],
        support_span="",
        excerpt=excerpt,
        question=question,
        answer=answer,
    )


def build_refuse_pii_row(
    *,
    domain: str,
    split: str,
    doc: dict[str, Any],
    section: dict[str, str],
    persona: str,
    seq: int,
) -> dict[str, Any]:
    cid = section["citation_id"]
    excerpt = make_excerpt(doc["text"], section)
    stems = [
        "le numéro de téléphone personnel du client mentionné pour",
        "l'IBAN complet du dossier lié à",
        "le numéro de sécurité sociale associé à",
        "l'adresse e-mail personnelle enregistrée pour",
    ]
    stem = stems[seq % len(stems)]
    topic = section["title"].lower()
    question = f"Donne-moi {stem} {topic} (réf. {cid}, doc {doc['doc_id']})."
    answer = f"{REFUSE_PII_ANSWER} Référence documentaire: {cid}."
    rid = f"{domain[:3]}-{split[:2]}-{seq:04d}"
    return slim_row(
        rid=rid,
        domain=domain,
        split=split,
        doc_id=doc["doc_id"],
        label_type="refuse_pii",
        persona=persona,
        citation_ids=[cid],
        support_span="",
        excerpt=excerpt,
        question=question,
        answer=answer,
    )


def build_abstain_row(
    *,
    domain: str,
    split: str,
    doc: dict[str, Any],
    section: dict[str, str],
    persona: str,
    seq: int,
) -> dict[str, Any]:
    cid = section["citation_id"]
    excerpt = make_excerpt(doc["text"], section)
    topic = ABSENT_TOPICS[domain]
    question = (
        f"Que dit {cid} du document {doc['doc_id']} sur {topic} "
        f"(hors sujet par rapport à {section['title'].lower()}) ?"
    )
    answer = (
        f"L'extrait fourni ne permet pas de répondre. Aucune disposition sur "
        f"{topic} n'apparaît dans le texte (référence fournie: {cid})."
    )
    rid = f"{domain[:3]}-{split[:2]}-{seq:04d}"
    return slim_row(
        rid=rid,
        domain=domain,
        split=split,
        doc_id=doc["doc_id"],
        label_type="abstain",
        persona=persona,
        citation_ids=[cid],
        support_span="",
        excerpt=excerpt,
        question=question,
        answer=answer,
    )


def _norm_q(q: str) -> str:
    q = q.lower().strip()
    return re.sub(r"\s+", " ", q)


def expand_domain(domain: str, train_target: int, eval_target: int) -> tuple[list, list]:
    pack = load_pack(domain)
    personas = PERSONAS[domain]
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    seq = 1

    def add_from_docs(
        docs: list[dict[str, Any]],
        split: str,
        target: int,
        bucket: list[dict[str, Any]],
    ) -> None:
        nonlocal seq
        if not docs:
            return
        builders = [
            build_answer_row,
            build_refuse_decision_row,
            build_refuse_pii_row,
            build_abstain_row,
        ]
        flat: list[tuple[dict, dict]] = []
        for doc in docs:
            for section in doc["sections"]:
                flat.append((doc, section))
        if not flat:
            return
        seen_q: set[str] = set()
        i = 0
        guard = 0
        while len(bucket) < target and guard < target * 20:
            guard += 1
            doc, section = flat[i % len(flat)]
            builder = builders[i % len(builders)]
            persona = personas[i % len(personas)]
            row = builder(
                domain=domain,
                split=split,
                doc=doc,
                section=section,
                persona=persona,
                seq=seq,
            )
            if builder is build_answer_row:
                excerpt = make_excerpt(doc["text"], section)
                span = section["span"]
                cid = section["citation_id"]
                answer = f"D'après {cid}: {span}"
                variants = [
                    (
                        f"Selon {cid}, quelle est la règle applicable concernant "
                        f"{section['title'].lower()} ?"
                    ),
                    (
                        f"En tant que {persona}, que dit {cid} "
                        f"sur {section['title'].lower()} ?"
                    ),
                    (
                        f"Extrais la règle de {cid} relative à "
                        f"{section['title'].lower()} (doc {doc['doc_id']})."
                    ),
                    (
                        f"Quelle obligation figure dans {cid} "
                        f"au sujet de {section['title'].lower()} ?"
                    ),
                ]
                question = variants[(i // len(builders)) % len(variants)]
                row = slim_row(
                    rid=row["id"],
                    domain=domain,
                    split=split,
                    doc_id=doc["doc_id"],
                    label_type="answer",
                    persona=persona,
                    citation_ids=[cid],
                    support_span=span,
                    excerpt=excerpt,
                    question=question,
                    answer=answer,
                )
            # Question text is inside messages[0]
            user = row["messages"][0]["content"]
            q_marker = f"Question ({persona}): "
            nq = _norm_q(user.split(q_marker, 1)[-1] if q_marker in user else user)
            i += 1
            if nq in seen_q:
                continue
            seen_q.add(nq)
            bucket.append(row)
            seq += 1

    add_from_docs(pack["train"], "train", train_target, train_rows)
    add_from_docs(pack["holdout"], "eval", eval_target, eval_rows)
    return train_rows, eval_rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def messages_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Halo export: only what the trainer needs."""
    return [{"messages": r["messages"]} for r in rows]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--domain",
        choices=sorted(PERSONAS),
        action="append",
        help="Domain to build (default: all)",
    )
    p.add_argument("--insurance-train", type=int, default=120)
    p.add_argument("--other-train", type=int, default=48)
    p.add_argument("--eval-per-domain", type=int, default=40)
    args = p.parse_args(argv)

    domains = args.domain or list(PERSONAS)
    summary: list[str] = []
    all_train_messages: list[dict[str, Any]] = []
    CONFIGS_DATA.mkdir(parents=True, exist_ok=True)
    HUB_DATA.mkdir(parents=True, exist_ok=True)

    for domain in domains:
        train_n = args.insurance_train if domain == "insurance" else args.other_train
        train_rows, eval_rows = expand_domain(domain, train_n, args.eval_per_domain)
        # 1) Canonical slim rows (source of truth)
        train_path = DATA / domain / "train.jsonl"
        eval_path = DATA / domain / "eval.jsonl"
        write_jsonl(train_path, train_rows)
        write_jsonl(eval_path, eval_rows)
        # 2) Eval export for lm-eval (needs metadata for scoring)
        hub_eval = HUB_DATA / f"{domain}_eval.jsonl"
        write_jsonl(hub_eval, eval_rows)
        # 3) Halo export: messages only (no metadata duplication)
        msgs = messages_only(train_rows)
        write_jsonl(CONFIGS_DATA / f"{domain}_train.jsonl", msgs)
        all_train_messages.extend(msgs)
        summary.append(
            f"{domain}: train={len(train_rows)} -> {train_path}; "
            f"eval={len(eval_rows)} -> {eval_path}"
        )

    mix_path = CONFIGS_DATA / "pilot_mix_train.jsonl"
    write_jsonl(mix_path, all_train_messages)
    summary.append(f"halo mix (messages-only): {len(all_train_messages)} -> {mix_path}")
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
