"""Tavily: search and markdown extraction over its JSON API."""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable, Sequence
from datetime import datetime, timezone

from posttrain.websearch.transport import request_json
from posttrain.websearch.types import Page, SearchHit

logger = logging.getLogger(__name__)

API_KEY_ENV = "TAVILY_API_KEY"
BASE_URL = "https://api.tavily.com"
EXTRACT_BATCH = 20  # Tavily's per-call URL limit

Post = Callable[[str, dict, str], dict]


def post_json(url: str, body: dict, api_key: str) -> dict:
    """The decoded JSON reply to a bearer-authenticated POST (retries as ``request_json``)."""
    return request_json(url, body=body, headers={"Authorization": f"Bearer {api_key}"})


class TavilyBackend:
    name = "tavily"

    def __init__(self, api_key: str, *, base_url: str = BASE_URL, post: Post = post_json):
        self.api_key, self.base_url, self._post = api_key, base_url.rstrip("/"), post
        self._usage = {"calls": 0, "credits": 0}
        self._lock = threading.Lock()

    @property
    def usage(self) -> dict[str, int]:
        """Calls made and the credits the API reported billing so far."""
        with self._lock:
            return dict(self._usage)

    def search(self, query: str, *, max_results: int = 10, domains: Sequence[str] | None = None, depth: str = "basic") -> list[SearchHit]:
        body: dict = {"query": query, "max_results": max_results, "search_depth": depth, "include_usage": True}
        if domains:
            body["include_domains"] = list(domains)
        reply = self._call("search", body)
        return [
            SearchHit(url=r["url"], title=r.get("title") or "", snippet=r.get("content") or "", score=float(r.get("score") or 0))
            for r in reply.get("results", [])
        ]

    def extract(self, urls: Sequence[str], *, depth: str = "basic") -> list[Page]:
        """Markdown pages for ``urls``; a URL Tavily could not read is logged and omitted."""
        pages: list[Page] = []
        for start in range(0, len(urls), EXTRACT_BATCH):
            body = {"urls": list(urls[start : start + EXTRACT_BATCH]), "extract_depth": depth, "format": "markdown", "include_usage": True}
            reply = self._call("extract", body)
            fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for failed in reply.get("failed_results", []):
                logger.warning("tavily could not extract %s: %s", failed.get("url"), failed.get("error"))
            for r in reply.get("results", []):
                markdown = r.get("raw_content") or ""
                pages.append(
                    Page(
                        url=r["url"],
                        title=r.get("title") or "",
                        markdown=markdown,
                        backend=self.name,
                        fetched_at=fetched_at,
                        sha256=hashlib.sha256(markdown.encode()).hexdigest(),
                    )
                )
        return pages

    def _call(self, endpoint: str, body: dict) -> dict:
        reply = self._post(f"{self.base_url}/{endpoint}", body, self.api_key)
        with self._lock:
            self._usage["calls"] += 1
            self._usage["credits"] += (reply.get("usage") or {}).get("credits", 0)
        return reply
