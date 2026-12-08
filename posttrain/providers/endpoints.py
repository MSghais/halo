"""The OpenAI-compatible providers in providers.yaml and the endpoint a run resolves from them."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROVIDERS_FILE = Path(__file__).with_name("providers.yaml")


@dataclass(frozen=True)
class Endpoint:
    provider: str
    base_url: str
    model: str
    api_key: str
    extra_body: Mapping[str, Any] = field(default_factory=dict)


def load_providers() -> dict[str, dict]:
    """Provider name -> its ``providers.yaml`` row."""
    return yaml.safe_load(PROVIDERS_FILE.read_text(encoding="utf-8"))["providers"]


def _row(provider: str) -> dict:
    providers = load_providers()
    if provider not in providers:
        raise ValueError(f"provider {provider!r} is not one of {sorted(providers)}")
    return providers[provider]


def resolve_model(provider: str, model: str | None = None) -> str | None:
    """``model`` when given, else the provider's default; ``None`` when it has none."""
    return model or _row(provider)["model"]


def resolve_endpoint(
    provider: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    env: Mapping[str, str] = os.environ,
) -> Endpoint:
    """The endpoint for ``provider``, each field overridable. The key falls back to the
    provider's ``api_key_env`` variable. Raises ValueError for an unknown provider, a missing
    model or a missing key, naming the setting to fill."""
    row = _row(provider)
    resolved_model = resolve_model(provider, model)
    if not resolved_model:
        raise ValueError(f"provider {provider!r} has no default model: name one")
    resolved_key = api_key or env.get(row["api_key_env"])
    if not resolved_key:
        raise ValueError(f"no API key for provider {provider!r}: set {row['api_key_env']} (a gitignored .env)")
    return Endpoint(
        provider=provider,
        base_url=(base_url or row["base_url"]).rstrip("/"),
        model=resolved_model,
        api_key=resolved_key,
        extra_body=dict(row.get("extra_body") or {}),
    )
