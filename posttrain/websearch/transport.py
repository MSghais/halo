"""JSON over HTTPS with retry and backoff, shared by every web backend."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping

RETRIES = 5
TIMEOUT_SEC = 120


def request_json(url: str, *, body: dict | None = None, headers: Mapping[str, str] | None = None) -> dict:
    """The decoded JSON reply to a GET, or a POST when ``body`` is given. Retries 429, 5xx and
    network errors with backoff; any other 4xx raises RuntimeError at once, since the API will
    never accept it."""
    data = json.dumps(body).encode() if body is not None else None
    all_headers = {**({"Content-Type": "application/json"} if data is not None else {}), **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=all_headers)
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as err:
            if err.code != 429 and err.code < 500:
                raise RuntimeError(f"{url} HTTP {err.code}: {err.read()[:500]!r}") from err
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"{url} unreachable after {RETRIES} attempts")
