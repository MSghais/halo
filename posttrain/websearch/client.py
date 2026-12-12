"""The client a caller uses: one backend behind a disk cache and the licence policy."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from posttrain.websearch.cache import CACHE_DIR, DiskCache
from posttrain.websearch.licensing import LicensePolicy, load_policy
from posttrain.websearch.tavily import API_KEY_ENV, TavilyBackend
from posttrain.websearch.types import Page, SearchHit


class SearchBackend(Protocol):
    name: str

    @property
    def usage(self) -> dict[str, int]: ...

    def search(self, query: str, *, max_results: int, domains: Sequence[str] | None, depth: str) -> list[SearchHit]: ...

    def extract(self, urls: Sequence[str], *, depth: str) -> list[Page]: ...


class SearchClient:
    """``cache_dir=None`` always calls the API. ``offline`` serves the cache only: a miss raises
    LookupError, which pins a run to the pages it already fetched."""

    def __init__(self, backend: SearchBackend, *, policy: LicensePolicy | None = None, cache_dir: Path | None = CACHE_DIR, offline: bool = False):
        self.backend = backend
        self.cache = DiskCache(cache_dir, offline=offline)
        self.policy = policy or load_policy()

    @property
    def usage(self) -> dict[str, int]:
        """The backend's calls and credits, plus the requests the cache answered."""
        return {**self.backend.usage, "cache_hits": self.cache.hits}

    def search(self, query: str, *, max_results: int = 10, domains: Sequence[str] | None = None, depth: str = "basic") -> list[SearchHit]:
        key = {"backend": self.backend.name, "op": "search", "query": query, "max_results": max_results, "domains": sorted(domains or []), "depth": depth}
        cached = self.cache.read(key)
        if cached is not None:
            return [SearchHit(**r) for r in cached]
        hits = self.backend.search(query, max_results=max_results, domains=domains, depth=depth)
        self.cache.write(key, [asdict(h) for h in hits])
        return hits

    def extract(self, urls: Sequence[str], *, depth: str = "basic") -> list[Page]:
        """Pages for ``urls`` with the licence policy applied, in the order given; a URL the
        backend could not read is omitted. Pages already cached are not fetched again."""
        keys = {url: {"backend": self.backend.name, "op": "extract", "url": url, "depth": depth} for url in dict.fromkeys(urls)}
        found: dict[str, Page] = {}
        for url, key in keys.items():
            cached = self.cache.read(key)
            if cached is not None:
                found[url] = Page(**cached[0])
        missing = [url for url in keys if url not in found]
        if missing:
            for page in self.backend.extract(missing, depth=depth):
                found[page.url] = page
                self.cache.write(keys[page.url], [asdict(page)])
        return [self.policy.apply(found[url]) for url in keys if url in found]

    def search_pages(self, query: str, *, max_results: int = 10, domains: Sequence[str] | None = None, depth: str = "basic") -> list[Page]:
        """Search, then extract only the hits whose domain the policy allows, so no credit goes to
        a page that could not be used."""
        hits = self.search(query, max_results=max_results, domains=domains, depth=depth)
        return self.extract([h.url for h in hits if self.policy.license_for(h.url)], depth=depth)


def open_client(*, api_key: str | None = None, env: Mapping[str, str] = os.environ, **client_args) -> SearchClient:
    """A Tavily client; the key falls back to ``TAVILY_API_KEY``. ``client_args`` go to SearchClient.
    Raises ValueError naming the variable when no key is found."""
    key = api_key or env.get(API_KEY_ENV)
    if not key:
        raise ValueError(f"no Tavily API key: set {API_KEY_ENV} (a gitignored .env)")
    return SearchClient(TavilyBackend(key), **client_args)
