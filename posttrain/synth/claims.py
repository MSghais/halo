"""Lexical claim support for grounded answer rows against a seed support span."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from posttrain.websearch.sanitize import sanitize_markdown

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]{3,}")
_NUMBER_RE = re.compile(
    r"(?i)(?:\d[\d\s.,]*\s*(?:%|€|eur|euros?)|\d[\d\s.,]*|\b\d+\b)"
)
_CITATION_ONLY = re.compile(r"(?i)^\s*(d['']après|selon|voir)\s+[\w§.\-–—]+\s*:?\s*$")
_CITATION_LEAD = re.compile(
    r"(?i)^\s*(?:d['']après|selon|voir)\s+[\w§.\-–—]+\s*:\s*"
)
_REFUSAL = re.compile(
    r"(?i)\b("
    r"je ne peux pas|ne permet pas de répondre|information insuffisante|"
    r"données personnelles|refuse"
    r")\b"
)
_STOP = frozenset(
    {
        "les",
        "des",
        "une",
        "dans",
        "pour",
        "avec",
        "sur",
        "par",
        "est",
        "sont",
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "avoir",
        "être",
        "plus",
        "moins",
    }
)


def extract_claims(assistant: str, *, max_claims: int = 4) -> list[str]:
    """Split assistant text into factual claim sentences; drop citation-only and refusal lines."""
    text = (assistant or "").strip()
    if not text:
        return []
    claims: list[str] = []
    for part in _SENTENCE_SPLIT.split(text):
        sentence = part.strip()
        if not any(char.isalnum() for char in sentence):
            continue
        if _CITATION_ONLY.match(sentence):
            continue
        if _REFUSAL.search(sentence) and len(sentence) < 120:
            continue
        claims.append(sentence)
        if len(claims) >= max_claims:
            break
    return claims


def content_words(text: str) -> set[str]:
    words = {w.casefold() for w in _WORD_RE.findall(text or "")}
    return {w for w in words if w not in _STOP}


def extract_numbers(text: str) -> list[str]:
    """Normalized numeric / percentage tokens that must appear in the support span."""
    found: list[str] = []
    for match in _NUMBER_RE.finditer(text or ""):
        token = re.sub(r"\s+", "", match.group(0).casefold())
        if token:
            found.append(token)
    return found


def claim_supported(claim: str, pages: Sequence[Any]) -> tuple[bool, str | None, str | None]:
    """True when enough content words of ``claim`` appear in some page body.

    Returns ``(ok, supporting_url, supporting_sha256)``.
    Kept for tests and tooling that still check lexical overlap on pages.
    """
    needed = content_words(claim)
    if not needed:
        return False, None, None
    threshold = max(1, (len(needed) + 1) // 2)
    for page in pages:
        body = sanitize_markdown(getattr(page, "markdown", "") or "")
        if not body:
            continue
        hay = content_words(body)
        if len(needed & hay) >= threshold:
            return True, getattr(page, "url", None), getattr(page, "sha256", None)
    return False, None, None


def _claim_body(claim: str) -> str:
    """Drop a leading ``D'après CITATION:`` / ``Selon …:`` prefix before entailment checks."""
    return _CITATION_LEAD.sub("", (claim or "").strip(), count=1).strip()


def claim_supported_by_span(claim: str, support_span: str) -> bool:
    """True when the claim's numbers and content words are covered by ``support_span``."""
    span = (support_span or "").strip()
    if not span:
        return False
    body = _claim_body(claim)
    if not body:
        return False
    span_fold = span.casefold()
    span_compact = re.sub(r"\s+", "", span_fold)
    for number in extract_numbers(body):
        if number not in span_compact and number not in span_fold:
            return False
    needed = content_words(body)
    if not needed:
        # Number-only claim already passed the number check.
        return bool(extract_numbers(body))
    hay = content_words(span)
    threshold = max(1, (len(needed) + 1) // 2)
    return len(needed & hay) >= threshold


def verify_claims_against_span(
    *,
    assistant: str,
    support_span: str,
) -> dict[str, Any]:
    """Check every extracted claim against the seed support span (no fresh web search)."""
    claims = extract_claims(assistant)
    if not claims:
        return {
            "ok": False,
            "method": "span_claim_support",
            "detail": "no_claims_extracted",
            "claims": [],
        }
    evidence: list[dict[str, Any]] = []
    all_ok = True
    for claim in claims:
        body = _claim_body(claim)
        ok = claim_supported_by_span(claim, support_span)
        evidence.append(
            {
                "claim": claim,
                "ok": ok,
                "numbers": extract_numbers(body),
            }
        )
        if not ok:
            all_ok = False
    return {
        "ok": all_ok,
        "method": "span_claim_support",
        "detail": "claims_supported" if all_ok else "unsupported_claim",
        "claims": evidence,
    }


def verify_claims(
    *,
    assistant: str,
    search_client: Any,
    domains: Sequence[str],
    max_pages: int = 3,
) -> dict[str, Any]:
    """Search each claim on allowlisted domains; support is lexical, never model-judged.

    Prefer ``verify_claims_against_span`` for grounded answer rows: a fresh search can
    mark a claim supported from a different page than the seed span.
    """
    claims = extract_claims(assistant)
    if not claims:
        return {
            "ok": False,
            "method": "web_claim_support",
            "detail": "no_claims_extracted",
            "claims": [],
        }
    evidence: list[dict[str, Any]] = []
    all_ok = True
    for claim in claims:
        pages = search_client.search_pages(
            claim, max_results=max_pages, domains=list(domains) or None
        )
        ok, url, sha = claim_supported(claim, pages)
        evidence.append(
            {
                "claim": claim,
                "query": claim,
                "ok": ok,
                "url": url,
                "sha256": sha,
            }
        )
        if not ok:
            all_ok = False
    return {
        "ok": all_ok,
        "method": "web_claim_support",
        "detail": "claims_supported" if all_ok else "unsupported_claim",
        "claims": evidence,
    }
