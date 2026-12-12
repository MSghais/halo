"""The on-disk request cache that pins a dataset build to the pages it fetched."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "runs" / "websearch-cache"


class DiskCache:
    """JSON records keyed by a request dict. ``cache_dir=None`` caches nothing. ``offline`` serves
    the cache only: a miss raises LookupError, which pins a run to what it already fetched."""

    def __init__(self, cache_dir: Path | None = CACHE_DIR, *, offline: bool = False):
        if offline and cache_dir is None:
            raise ValueError("offline needs a cache_dir to read from")
        self.cache_dir, self.offline = cache_dir, offline
        self._hits = 0
        self._lock = threading.Lock()

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    def read(self, key: dict) -> list[dict] | None:
        path = self._path(key) if self.cache_dir else None
        found = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None
        if found is None and self.offline:
            raise LookupError(f"offline cache miss: {key}")
        if found is not None:
            with self._lock:
                self._hits += 1
        return found

    def write(self, key: dict, records: list[dict]) -> None:
        if self.cache_dir is None:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _path(self, key: dict) -> Path:
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.json"
