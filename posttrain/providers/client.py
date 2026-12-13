"""A retrying chat-completions client for one OpenAI-compatible endpoint, with usage counting."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from posttrain.providers.endpoints import Endpoint

DEFAULT_RETRIES = 30
DEFAULT_TIMEOUT_SEC = 600
REASONING_KEYS = ("reasoning_content", "reasoning")


@dataclass(frozen=True)
class ChatReply:
    """The visible reply and the provider's separate reasoning trace ("" when it sent none)."""

    text: str
    thinking: str


class ChatClient:
    def __init__(self, endpoint: Endpoint, *, retries: int = DEFAULT_RETRIES, timeout: int = DEFAULT_TIMEOUT_SEC):
        self.endpoint, self.retries, self.timeout = endpoint, retries, timeout
        self._usage = {"calls": 0, "retries": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._lock = threading.Lock()

    @property
    def usage(self) -> dict[str, int]:
        """Calls, retries and the provider-reported token counts billed so far."""
        with self._lock:
            return dict(self._usage)

    def complete(
        self,
        prompt: str | list[dict],
        *,
        response_format: dict | None = None,
        reasoning_effort: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """The visible reply text; see ``complete_reply``."""
        return self.complete_reply(
            prompt,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_tokens=max_tokens,
        ).text

    def complete_reply(
        self,
        prompt: str | list[dict],
        *,
        response_format: dict | None = None,
        reasoning_effort: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatReply:
        """The reply to one user turn or a full chat message list. Retries 429, 5xx and network errors with backoff;
        any other 4xx raises RuntimeError at once, since the endpoint will never accept it.
        ``temperature`` and ``max_tokens`` are sent only when the caller passes them; the
        endpoint's ``extra_body`` fills the rest of the body."""
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {**self.endpoint.extra_body, "model": self.endpoint.model, "messages": messages}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        if response_format:
            body["response_format"] = response_format
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        req = urllib.request.Request(
            f"{self.endpoint.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.endpoint.api_key}", "Content-Type": "application/json"},
        )
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    reply = json.loads(resp.read())
            except urllib.error.HTTPError as err:
                if err.code != 429 and err.code < 500:
                    raise RuntimeError(f"{self.endpoint.provider} HTTP {err.code}: {err.read()[:500]!r}") from err
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
            else:
                usage = reply.get("usage") or {}
                with self._lock:
                    self._usage["calls"] += 1
                    self._usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
                    self._usage["completion_tokens"] += usage.get("completion_tokens", 0)
                message = reply["choices"][0].get("message") or {}
                return ChatReply(text=message_text(message), thinking=message_thinking(message))
            with self._lock:
                self._usage["retries"] += 1
            time.sleep(min(60, 2**attempt))
        raise RuntimeError(f"{self.endpoint.provider} unreachable after {self.retries} attempts")


def message_text(message: dict[str, Any]) -> str:
    """Visible assistant text. Reasoning models often leave ``content`` empty and put the
    answer in ``reasoning_content`` / ``reasoning``; prefer ``content`` when both are set."""
    for key in ("content", *REASONING_KEYS):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def message_thinking(message: dict[str, Any]) -> str:
    """The separate reasoning trace, or "" when ``content`` is empty and the trace already is the text."""
    content = message.get("content")
    if not (isinstance(content, str) and content.strip()):
        return ""
    for key in REASONING_KEYS:
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""
