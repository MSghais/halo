"""NVD CVE API 2.0: analysed CVE records with CVSS v3.1, CWE and CISA KEV fields, cached on disk."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from posttrain.websearch.cache import CACHE_DIR, DiskCache
from posttrain.websearch.licensing import LicensePolicy, load_policy
from posttrain.websearch.sanitize import sanitize_markdown
from posttrain.websearch.transport import request_json

API_KEY_ENV = "NVD_API_KEY"
BASE_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
DETAIL_URL = "https://nvd.nist.gov/vuln/detail/"
PAGE_SIZE = 2000  # the API's resultsPerPage ceiling
MAX_WINDOW_DAYS = 120  # the API refuses a wider publication-date range
# NVD allows 5 requests per rolling 30 s without a key and 50 with one.
REQUEST_INTERVAL_SEC = {False: 6.5, True: 0.7}
NVD_PRIMARY_SOURCE = "nvd@nist.gov"

Get = Callable[..., dict]  # (url, *, headers) -> decoded JSON, as request_json


@dataclass(frozen=True)
class KevEntry:
    """A CISA Known Exploited Vulnerabilities listing as NVD carries it."""

    name: str
    date_added: date
    action_due: date
    required_action: str


@dataclass(frozen=True)
class CveRecord:
    """One analysed CVE: NVD's primary CVSS v3.1 metric and CWE, plus its KEV entry if any."""

    cve_id: str
    published: date
    description: str
    cvss_vector: str
    cvss_score: float
    cvss_severity: str
    cwes: tuple[str, ...]
    kev: KevEntry | None
    url: str
    license: str
    fetched_at: str
    sha256: str


def _primary_cvss31(metrics: Mapping) -> dict | None:
    for metric in metrics.get("cvssMetricV31") or []:
        if metric.get("source") == NVD_PRIMARY_SOURCE and metric.get("type") == "Primary":
            return metric.get("cvssData") or None
    return None


def _primary_cwes(weaknesses: list) -> tuple[str, ...]:
    for weakness in weaknesses or []:
        if weakness.get("source") == NVD_PRIMARY_SOURCE and weakness.get("type") == "Primary":
            values = [d.get("value", "") for d in weakness.get("description") or []]
            return tuple(sorted({v for v in values if v.startswith("CWE-")}))
    return ()


def _kev(cve: Mapping) -> KevEntry | None:
    if not (cve.get("cisaExploitAdd") and cve.get("cisaActionDue")):
        return None
    return KevEntry(
        name=str(cve.get("cisaVulnerabilityName") or ""),
        date_added=date.fromisoformat(cve["cisaExploitAdd"]),
        action_due=date.fromisoformat(cve["cisaActionDue"]),
        required_action=str(cve.get("cisaRequiredAction") or ""),
    )


def parse_cve(cve: Mapping, *, license: str, fetched_at: str) -> CveRecord | None:
    """A record for one API ``cve`` object; None when it is rejected, has no English description
    or carries no NVD primary CVSS v3.1 metric."""
    if str(cve.get("vulnStatus") or "").startswith("Reject"):
        return None
    description = next((d.get("value", "") for d in cve.get("descriptions") or [] if d.get("lang") == "en"), "")
    description = sanitize_markdown(description)
    cvss = _primary_cvss31(cve.get("metrics") or {})
    if not description or cvss is None:
        return None
    return CveRecord(
        cve_id=str(cve["id"]),
        published=date.fromisoformat(str(cve["published"])[:10]),
        description=description,
        cvss_vector=str(cvss["vectorString"]),
        cvss_score=float(cvss["baseScore"]),
        cvss_severity=str(cvss["baseSeverity"]),
        cwes=_primary_cwes(cve.get("weaknesses") or []),
        kev=_kev(cve),
        url=f"{DETAIL_URL}{cve['id']}",
        license=license,
        fetched_at=fetched_at,
        sha256=hashlib.sha256(json.dumps(cve, sort_keys=True).encode()).hexdigest(),
    )


def publication_windows(start: date, end: date) -> Iterator[tuple[date, date]]:
    """Inclusive ``[start, end]`` cut into consecutive windows the API accepts."""
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    lo = start
    while lo <= end:
        hi = min(end, lo + timedelta(days=MAX_WINDOW_DAYS - 1))
        yield lo, hi
        lo = hi + timedelta(days=1)


class NvdClient:
    """CVE records by publication window. Pages go through the disk cache, so a rebuild with
    ``offline=True`` reads exactly the text an earlier run fetched."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        get: Get = request_json,
        policy: LicensePolicy | None = None,
        cache_dir=CACHE_DIR,
        offline: bool = False,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api_key, self._get, self._sleep = api_key, get, sleep
        self.cache = DiskCache(cache_dir, offline=offline)
        label = (policy or load_policy()).license_for(DETAIL_URL)
        if label is None:
            raise ValueError("nvd.nist.gov is not on the licence allowlist (websearch/licensing.yaml)")
        self.license = label
        self._interval = REQUEST_INTERVAL_SEC[bool(api_key)]
        self._last_call = float("-inf")
        self._calls = 0
        self._lock = threading.Lock()

    @property
    def usage(self) -> dict[str, int]:
        with self._lock:
            return {"calls": self._calls, "cache_hits": self.cache.hits}

    def records(self, *, start: date, end: date, kev_only: bool = False, limit: int | None = None) -> list[CveRecord]:
        """Usable records published in ``[start, end]``, oldest window first, at most ``limit``."""
        found: list[CveRecord] = []
        for lo, hi in publication_windows(start, end):
            index = 0
            while True:
                page = self._page(lo, hi, kev_only=kev_only, start_index=index)
                reply, fetched_at = page["reply"], page["fetched_at"]
                for item in reply.get("vulnerabilities") or []:
                    record = parse_cve(item["cve"], license=self.license, fetched_at=fetched_at)
                    if record is not None:
                        found.append(record)
                        if limit is not None and len(found) >= limit:
                            return found
                index += int(reply.get("resultsPerPage") or 0)
                if not reply.get("resultsPerPage") or index >= int(reply.get("totalResults") or 0):
                    break
        return found

    def _page(self, lo: date, hi: date, *, kev_only: bool, start_index: int) -> dict:
        key = {"backend": "nvd", "op": "cves", "start": lo.isoformat(), "end": hi.isoformat(), "kev_only": kev_only, "start_index": start_index, "page_size": PAGE_SIZE}
        cached = self.cache.read(key)
        if cached is not None:
            return cached[0]
        query = (
            f"pubStartDate={lo.isoformat()}T00:00:00.000&pubEndDate={hi.isoformat()}T23:59:59.999"
            f"&resultsPerPage={PAGE_SIZE}&startIndex={start_index}&noRejected"
        )
        if kev_only:
            query += "&hasKev"
        wait = self._last_call + self._interval - time.monotonic()
        if wait > 0:
            self._sleep(wait)
        reply = self._get(f"{BASE_URL}?{query}", headers={"apiKey": self.api_key} if self.api_key else {})
        self._last_call = time.monotonic()
        with self._lock:
            self._calls += 1
        page = {"reply": reply, "fetched_at": datetime.now(UTC).isoformat(timespec="seconds")}
        self.cache.write(key, [page])
        return page


def open_nvd_client(*, env: Mapping[str, str] = os.environ, **client_args) -> NvdClient:
    """An NVD client; ``NVD_API_KEY`` is optional and only raises the request rate."""
    return NvdClient(api_key=env.get(API_KEY_ENV) or None, **client_args)
