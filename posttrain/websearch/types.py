"""The records a backend returns; the client stamps pages with the licence verdict."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str
    snippet: str
    score: float


@dataclass(frozen=True)
class Page:
    """One extracted page. ``allowed``, ``license`` and ``deny_reason`` come from the licence
    policy; a backend returns the page with ``allowed`` false and no reason."""

    url: str
    title: str
    markdown: str
    backend: str
    fetched_at: str
    sha256: str
    license: str | None = None
    allowed: bool = False
    deny_reason: str | None = None
