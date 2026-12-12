"""Pinned public security catalogs (MITRE ATT&CK STIX, NIST SP 800-53 OSCAL), fetched once and
cached; the licence comes from the allowlist entry of each catalog's canonical page."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from posttrain.websearch.cache import CACHE_DIR, DiskCache
from posttrain.websearch.licensing import LicensePolicy, load_policy
from posttrain.websearch.transport import request_json


@dataclass(frozen=True)
class PinnedCatalog:
    """A catalog file at an immutable URL. ``page_url`` is the publisher's page: the allowlist
    and the row citations use it, never the raw mirror."""

    name: str
    page_url: str
    data_url: str


ATTACK_ENTERPRISE = PinnedCatalog(
    name="mitre-attack-enterprise-20.1",
    page_url="https://attack.mitre.org/",
    data_url=(
        "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
        "a8db2f52eb933c9c99060c123e088b3326d3a607/enterprise-attack/enterprise-attack-20.1.json"
    ),
)
NIST_SP800_53 = PinnedCatalog(
    name="nist-sp800-53-rev5.2.0",
    page_url="https://csrc.nist.gov/pubs/sp/800/53/r5/upd1/final",
    data_url=(
        "https://raw.githubusercontent.com/usnistgov/oscal-content/"
        "5006f18c8047643eaa70e35dd0d20a58bcc41856/nist.gov/SP800-53/rev5/json/NIST_SP-800-53_rev5_catalog.json"
    ),
)


@dataclass(frozen=True)
class FetchedCatalog:
    catalog: PinnedCatalog
    data: dict[str, Any]
    license: str
    sha256: str
    fetched_at: str

    def source(self) -> dict[str, Any]:
        """Row provenance for seeds built from this catalog."""
        return {
            "hub": self.catalog.name,
            "license": self.license,
            "urls": [self.catalog.page_url, self.catalog.data_url],
            "sha256": [self.sha256],
            "fetched_at": self.fetched_at,
        }


def load_catalog(
    catalog: PinnedCatalog,
    *,
    get: Callable[..., dict] = request_json,
    policy: LicensePolicy | None = None,
    cache_dir: Path | None = CACHE_DIR,
    offline: bool = False,
) -> FetchedCatalog:
    """The catalog's JSON, from the cache when present. Raises ValueError when the publisher's
    page is not on the licence allowlist, before any download."""
    label = (policy or load_policy()).license_for(catalog.page_url)
    if label is None:
        raise ValueError(f"{catalog.page_url} is not on the licence allowlist (websearch/licensing.yaml)")
    cache = DiskCache(cache_dir, offline=offline)
    key = {"backend": "catalog", "url": catalog.data_url}
    cached = cache.read(key)
    if cached is not None:
        entry = cached[0]
    else:
        entry = {"data": get(catalog.data_url), "fetched_at": datetime.now(UTC).isoformat(timespec="seconds")}
        cache.write(key, [entry])
    digest = hashlib.sha256(json.dumps(entry["data"], sort_keys=True).encode()).hexdigest()
    return FetchedCatalog(catalog, entry["data"], label, digest, entry["fetched_at"])
