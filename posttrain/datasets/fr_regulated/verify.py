#!/usr/bin/env python3
"""Verify open-book French regulated-document JSONL rows (slim schema v2).

Text lives once in ``messages``. Metadata: id, domain, split, doc_id,
label_type, persona, citation_ids, support_span.

    python datasets/fr_regulated/verify.py datasets/fr_regulated/data/insurance/train.jsonl
    python datasets/fr_regulated/verify.py --train ... --eval ... --holdout-docs ...
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ALLOWED_LABELS = frozenset({"answer", "refuse_decision", "refuse_pii", "abstain"})
ALLOWED_DOMAINS = frozenset(
    {"insurance", "banking", "health_docs", "admin", "utilities"}
)
REQUIRED = (
    "id",
    "domain",
    "split",
    "doc_id",
    "label_type",
    "persona",
    "citation_ids",
    "support_span",
    "messages",
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+33|0033|0)\s*[1-9](?:[\s.-]*\d{2}){4}")
NIR_RE = re.compile(
    r"\b[12]\s?\d{2}\s?(?:0[1-9]|1[0-2])\s?\d{2}\s?\d{3}\s?\d{3}\s?\d{2}\b"
)
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[\s]?\d{4}){3,7}\b")

USER_RE = re.compile(
    r"^Document:\n(?P<excerpt>.*?)\n\nQuestion \((?P<persona>[^)]+)\): (?P<question>.*)\Z",
    re.DOTALL,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{i}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise SystemExit(f"{path}:{i}: row must be a JSON object")
            rows.append(obj)
    return rows


def find_pii(text: str) -> list[str]:
    hits: list[str] = []
    for name, rx in (
        ("email", EMAIL_RE),
        ("phone", PHONE_RE),
        ("nir", NIR_RE),
        ("iban", IBAN_RE),
    ):
        if rx.search(text or ""):
            hits.append(name)
    return hits


def parse_messages(row: dict[str, Any]) -> tuple[str, str, str, str] | None:
    """Return (excerpt, persona_in_prompt, question, answer) or None if malformed."""
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    user = messages[0].get("content") if isinstance(messages[0], dict) else None
    asst = messages[-1].get("content") if isinstance(messages[-1], dict) else None
    if not isinstance(user, str) or not isinstance(asst, str):
        return None
    m = USER_RE.match(user.strip())
    if not m:
        return None
    return m.group("excerpt"), m.group("persona"), m.group("question"), asst


def normalize_question(q: str) -> str:
    q = q.lower().strip()
    q = re.sub(r"\s+", " ", q)
    q = re.sub(r"[^\w\sàâäéèêëïîôùûüç-]", "", q)
    return q


def char_ngrams(text: str, n: int = 20) -> set[str]:
    t = normalize_question(text)
    if len(t) < n:
        return {t} if t else set()
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def check_row(row: dict[str, Any], idx: int, source: str) -> list[str]:
    errs: list[str] = []
    prefix = f"{source}#{idx}"

    for key in REQUIRED:
        if key not in row:
            errs.append(f"{prefix}: missing field {key}")
    if errs:
        return errs

    # Reject leftover fat-schema fields so we stay slim.
    for legacy in ("excerpt", "question", "answer"):
        if legacy in row:
            errs.append(f"{prefix}: drop legacy field {legacy!r} (use messages)")

    if row["domain"] not in ALLOWED_DOMAINS:
        errs.append(f"{prefix}: unknown domain {row['domain']!r}")
    if row["label_type"] not in ALLOWED_LABELS:
        errs.append(f"{prefix}: unknown label_type {row['label_type']!r}")
    if row["split"] not in {"train", "eval"}:
        errs.append(f"{prefix}: split must be train|eval")

    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        errs.append(f"{prefix}: messages must be a list of ≥2 turns")
        return errs
    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    if roles[0] != "user" or roles[-1] != "assistant":
        errs.append(f"{prefix}: messages must start user and end assistant")

    parsed = parse_messages(row)
    if parsed is None:
        errs.append(f"{prefix}: user message must match Document/Question layout")
        return errs
    excerpt, persona_prompt, question, answer = parsed

    if persona_prompt != row.get("persona"):
        errs.append(
            f"{prefix}: persona {row.get('persona')!r} != prompt {persona_prompt!r}"
        )

    citation_ids = row["citation_ids"]
    if not isinstance(citation_ids, list) or not citation_ids:
        errs.append(f"{prefix}: citation_ids must be a non-empty list")
    else:
        for cid in citation_ids:
            if not isinstance(cid, str) or not cid.strip():
                errs.append(f"{prefix}: empty citation id")
                continue
            if cid not in excerpt:
                errs.append(f"{prefix}: citation_id {cid!r} not found in excerpt")

    label = row["label_type"]
    span = row.get("support_span") or ""
    if label == "answer":
        if not span:
            errs.append(f"{prefix}: answer rows need a non-empty support_span")
        elif span not in excerpt:
            errs.append(f"{prefix}: support_span is not a substring of excerpt")
        for cid in citation_ids if isinstance(citation_ids, list) else []:
            if isinstance(cid, str) and cid not in answer:
                errs.append(f"{prefix}: answer must mention citation_id {cid!r}")
    elif span and span not in excerpt:
        errs.append(f"{prefix}: support_span not in excerpt")

    for label_txt, text in (
        ("excerpt", excerpt),
        ("question", question),
        ("answer", answer),
    ):
        pii = find_pii(text)
        if pii:
            errs.append(f"{prefix}: PII in {label_txt}: {', '.join(pii)}")

    return errs


def check_holdout(
    train_rows: Iterable[dict[str, Any]],
    eval_rows: Iterable[dict[str, Any]],
    holdout_docs: set[str] | None,
) -> list[str]:
    errs: list[str] = []
    train_docs = {r["doc_id"] for r in train_rows}
    eval_docs = {r["doc_id"] for r in eval_rows}
    overlap = train_docs & eval_docs
    if overlap:
        errs.append(
            "document holdout violated; shared doc_ids: "
            + ", ".join(sorted(overlap))
        )
    if holdout_docs:
        bad_train = train_docs & holdout_docs
        if bad_train:
            errs.append(
                "train uses holdout docs: " + ", ".join(sorted(bad_train))
            )
        missing = holdout_docs - eval_docs
        if missing:
            errs.append(
                "WARN holdout docs unused in eval: "
                + ", ".join(sorted(missing))
            )
    return errs


def row_question(row: dict[str, Any]) -> str:
    parsed = parse_messages(row)
    if parsed:
        return parsed[2]
    return ""


def check_duplicates(
    rows: list[dict[str, Any]], threshold: float = 0.9
) -> list[str]:
    errs: list[str] = []
    grams = [(r.get("id"), char_ngrams(row_question(r))) for r in rows]
    for i in range(len(grams)):
        for j in range(i + 1, len(grams)):
            score = jaccard(grams[i][1], grams[j][1])
            if score >= threshold:
                errs.append(
                    f"near-duplicate questions {grams[i][0]} ~ {grams[j][0]} "
                    f"(jaccard={score:.2f})"
                )
    return errs


def check_ids_unique(rows: list[dict[str, Any]], source: str) -> list[str]:
    counts = Counter(r.get("id") for r in rows)
    return [
        f"{source}: duplicate id {rid!r} (n={n})"
        for rid, n in counts.items()
        if rid and n > 1
    ]


def verify_files(
    paths: list[Path],
    train_path: Path | None = None,
    eval_path: Path | None = None,
    holdout_docs: set[str] | None = None,
    skip_dedup: bool = False,
) -> int:
    all_errs: list[str] = []
    all_rows: list[dict[str, Any]] = []

    for path in paths:
        rows = load_jsonl(path)
        all_rows.extend(rows)
        all_errs.extend(check_ids_unique(rows, str(path)))
        for i, row in enumerate(rows):
            all_errs.extend(check_row(row, i, str(path)))

    if train_path and eval_path:
        train_rows = load_jsonl(train_path)
        eval_rows = load_jsonl(eval_path)
        for msg in check_holdout(train_rows, eval_rows, holdout_docs):
            if msg.startswith("WARN"):
                print(msg)
            else:
                all_errs.append(msg)

    if not skip_dedup and all_rows:
        all_errs.extend(check_duplicates(all_rows))

    hard = [e for e in all_errs if not e.startswith("WARN")]
    for e in all_errs:
        print(("FAIL" if not e.startswith("WARN") else "WARN") + "  " + e)

    if hard:
        print(f"{len(hard)} failure(s)")
        return 1
    print(f"PASS  {len(all_rows)} row(s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jsonl", nargs="*", type=Path, help="JSONL files to check")
    p.add_argument("--train", type=Path, help="Train JSONL for holdout check")
    p.add_argument("--eval", type=Path, help="Eval JSONL for holdout check")
    p.add_argument(
        "--holdout-docs",
        type=str,
        default="",
        help="Comma-separated holdout doc_ids",
    )
    p.add_argument("--skip-dedup", action="store_true")
    args = p.parse_args(argv)

    paths = list(args.jsonl)
    if args.train:
        paths.append(args.train)
    if args.eval:
        paths.append(args.eval)
    seen: set[Path] = set()
    uniq: list[Path] = []
    for path in paths:
        rp = path.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(path)
    if not uniq:
        p.error("provide at least one JSONL path")

    holdout = {x.strip() for x in args.holdout_docs.split(",") if x.strip()}
    return verify_files(
        uniq,
        train_path=args.train,
        eval_path=args.eval,
        holdout_docs=holdout or None,
        skip_dedup=args.skip_dedup,
    )


if __name__ == "__main__":
    raise SystemExit(main())
