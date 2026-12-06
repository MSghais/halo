"""The domain allowlist that decides which pages may become source material."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from posttrain.websearch.types import Page

POLICY_FILE = Path(__file__).with_name("licensing.yaml")


@dataclass(frozen=True)
class LicensePolicy:
    allow: Mapping[str, str]  # domain -> licence label

    def license_for(self, url: str) -> str | None:
        """The licence label of the longest allowlisted domain ``url``'s host falls under, else None."""
        host = (urlsplit(url).hostname or "").lower()
        matches = [d for d in self.allow if host == d or host.endswith(f".{d}")]
        return self.allow[max(matches, key=len)] if matches else None

    def apply(self, page: Page) -> Page:
        """``page`` with ``license``, ``allowed`` and ``deny_reason`` set from its URL."""
        label = self.license_for(page.url)
        if label is None:
            return replace(page, license=None, allowed=False, deny_reason="domain is not on the allowlist")
        return replace(page, license=label, allowed=True, deny_reason=None)


def load_policy(path: Path = POLICY_FILE) -> LicensePolicy:
    """The policy in ``path`` (default: licensing.yaml)."""
    return LicensePolicy(allow=yaml.safe_load(path.read_text(encoding="utf-8"))["allow"])
