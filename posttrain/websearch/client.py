"""The client a caller uses: one backend behind a disk cache and the licence policy."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from posttrain.websearch.licensing import LicensePolicy, load_policy
from posttrain.websearch.tavily import API_KEY_ENV, TavilyBackend
from posttrain.websearch.types import Page, SearchHit

CACHE_DIR = Path(__file__).resolve().parent.parent / "runs" / "websearch-cache"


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
        if offline and cache_dir is None:
            raise ValueError("offline needs a cache_dir to read from")
        self.backend, self.cache_dir, self.offline = backend, cache_dir, offline
        self.policy = policy or load_policy()
        self._cache_hits = 0
        self._lock = threading.Lock()

    @property
    def usage(self) -> dict[str, int]:
        """The backend's calls and credits, plus the requests the cache answered."""
        with self._lock:
            return {**self.backend.usage, "cache_hits": self._cache_hits}

    def search(self, query: str, *, max_results: int = 10, domains: Sequence[str] | None = None, depth: str = "basic") -> list[SearchHit]:
        key = {"backend": self.backend.name, "op": "search", "query": query, "max_results": max_results, "domains": sorted(domains or []), "depth": depth}
        cached = self._read(key)
        if cached is not None:
            return [SearchHit(**r) for r in cached]
        hits = self.backend.search(query, max_results=max_results, domains=domains, depth=depth)
        self._write(key, [asdict(h) for h in hits])
        return hits

    def extract(self, urls: Sequence[str], *, depth: str = "basic") -> list[Page]:
        """Pages for ``urls`` with the licence policy applied, in the order given; a URL the
        backend could not read is omitted. Pages already cached are not fetched again."""
        keys = {url: {"backend": self.backend.name, "op": "extract", "url": url, "depth": depth} for url in dict.fromkeys(urls)}
        found: dict[str, Page] = {}
        for url, key in keys.items():
            cached = self._read(key)
            if cached is not None:
                found[url] = Page(**cached[0])
        missing = [url for url in keys if url not in found]
        if missing:
            for page in self.backend.extract(missing, depth=depth):
                found[page.url] = page
                self._write(keys[page.url], [asdict(page)])
        return [self.policy.apply(found[url]) for url in keys if url in found]

    def search_pages(self, query: str, *, max_results: int = 10, domains: Sequence[str] | None = None, depth: str = "basic") -> list[Page]:
        """Search, then extract only the hits whose domain the policy allows, so no credit goes to
        a page that could not be used."""
        hits = self.search(query, max_results=max_results, domains=domains, depth=depth)
        return self.extract([h.url for h in hits if self.policy.license_for(h.url)], depth=depth)

    def _path(self, key: dict) -> Path:
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.json"

    def _read(self, key: dict) -> list[dict] | None:
        path = self._path(key) if self.cache_dir else None
        found = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None
        if found is None and self.offline:
            raise LookupError(f"offline cache miss: {key}")
        if found is not None:
            with self._lock:
                self._cache_hits += 1
        return found

    def _write(self, key: dict, records: list[dict]) -> None:
        if self.cache_dir is None:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def open_client(*, api_key: str | None = None, env: Mapping[str, str] = os.environ, **client_args) -> SearchClient:
    """A Tavily client; the key falls back to ``TAVILY_API_KEY``. ``client_args`` go to SearchClient.
    Raises ValueError naming the variable when no key is found."""
    key = api_key or env.get(API_KEY_ENV)
    if not key:
        raise ValueError(f"no Tavily API key: set {API_KEY_ENV} (a gitignored .env)")
    return SearchClient(TavilyBackend(key), **client_args)
