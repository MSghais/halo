"""Lexical claim support for grounded answer rows against a seed support span."""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from posttrain.websearch.sanitize import sanitize_markdown

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n{2,}")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]{3,}")
_NUMBER_RE = re.compile(
    r"(?P<value>[+−-]?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?)"
    r"\s*(?P<unit>%|€|(?:eur|euros?|pour cent|jours?(?:\s+(?:ouvrés?|ouvrables?|calendaires?))?"
    r"|semaines?|mois|ans?|années?|heures?|h|minutes?|min|kilomètres?|km|kg|usd|chf)\b)?",
    re.IGNORECASE,
)
_UNIT_ALIASES = {
    "eur": "€",
    "euro": "€",
    "pour cent": "%",
    "heure": "h",
    "minute": "min",
    "kilomètre": "km",
    "année": "an",
}
_NUMBER_WORD = re.compile(
    r"\b(?:deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|treize|quatorze|"
    r"quinze|seize|vingts?|trente|quarante|cinquante|soixante|cents?|mille|millions?)\b"
)
_LOGIC = re.compile(
    r"\b(?:pas|jamais|aucune?|sans|sauf|hors|interdite?|non|ni|uniquement|plus|moins|"
    r"avant|après|minimum|maximum|supérieure?|inférieure?|plafond|plancher|not|never)\b|[<>≤≥]=?"
)
_CITATION_ONLY = re.compile(r"(?i)^\s*(d['’]après|selon|voir)\s+[\w§.\-–—]+\s*:?\s*$")
_CITATION_LEAD = re.compile(
    r"(?i)^\s*(?:d['’]après|selon|voir)\s+[\w§.\-–—]+\s*:\s*"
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
    }
)


def extract_claims(assistant: str) -> list[str]:
    """Keep every sentence except bare citations and punctuation."""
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
        claims.append(sentence)
    return claims


def content_words(text: str) -> set[str]:
    words = {w.casefold() for w in _WORD_RE.findall(text or "")}
    return {w for w in words if w not in _STOP}


def extract_numbers(text: str) -> list[str]:
    """Normalize French grouped decimals and preserve their units."""
    found: list[str] = []
    for match in _NUMBER_RE.finditer(text or ""):
        value = "".join(match["value"].split()).replace(",", ".").replace("−", "-")
        number = format(Decimal(value), "f")
        if "." in number:
            number = number.rstrip("0").rstrip(".")
        unit = (match["unit"] or "").casefold()
        if unit != "mois":
            unit = " ".join(word.removesuffix("s") for word in unit.split())
        found.append(number + _UNIT_ALIASES.get(unit, unit))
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
    """Require matching quantities, logical markers and words in one source sentence."""
    body = _claim_body(claim)
    numbers = extract_numbers(body)
    logic = _LOGIC.findall(body.casefold())
    number_words = _NUMBER_WORD.findall(body.casefold())
    needed = content_words(_NUMBER_RE.sub(" ", body))
    if not needed and not numbers:
        return False
    threshold = max(1, (len(needed) + 1) // 2)
    for sentence in _SENTENCE_SPLIT.split(support_span or ""):
        if logic != _LOGIC.findall(sentence.casefold()):
            continue
        if numbers != extract_numbers(sentence) or number_words != _NUMBER_WORD.findall(sentence.casefold()):
            continue
        if not needed or len(needed & content_words(sentence)) >= threshold:
            return True
    return False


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
