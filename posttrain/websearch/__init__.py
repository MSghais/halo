"""Web search and page extraction (Tavily) behind a disk cache and a domain/licence allowlist."""

from posttrain.websearch.client import SearchClient, open_client
from posttrain.websearch.licensing import LicensePolicy, load_policy
from posttrain.websearch.sanitize import sanitize_markdown
from posttrain.websearch.types import Page, SearchHit

__all__ = [
    "LicensePolicy",
    "Page",
    "SearchClient",
    "SearchHit",
    "load_policy",
    "open_client",
    "sanitize_markdown",
]
