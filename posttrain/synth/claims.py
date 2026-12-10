"""Lexical claim support for grounded web answer rows."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from posttrain.websearch.sanitize import sanitize_markdown

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]{3,}")
_CITATION_ONLY = re.compile(r"(?i)^\s*(d['']après|selon|voir)\s+[\w§.\-–—]+\s*:?\s*$")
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


def claim_supported(claim: str, pages: Sequence[Any]) -> tuple[bool, str | None, str | None]:
    """True when enough content words of ``claim`` appear in some page body.

    Returns ``(ok, supporting_url, supporting_sha256)``.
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


def verify_claims(
    *,
    assistant: str,
    search_client: Any,
    domains: Sequence[str],
    max_pages: int = 3,
) -> dict[str, Any]:
    """Search each claim on allowlisted domains; support is lexical, never model-judged."""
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
