"""OpenAI-compatible inference providers (OpenAI, Baseten, Nebius, OpenRouter): registry, endpoint, client."""

from posttrain.providers.client import ChatClient
from posttrain.providers.endpoints import Endpoint, load_providers, resolve_endpoint, resolve_model

__all__ = ["ChatClient", "Endpoint", "load_providers", "resolve_endpoint", "resolve_model"]
