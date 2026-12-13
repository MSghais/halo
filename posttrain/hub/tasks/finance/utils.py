"""Scoring helpers for document-grounded finance filing lm-eval tasks."""

from __future__ import annotations

import re
from typing import Any


def doc_to_text(doc: dict[str, Any]) -> str:
    messages = doc.get("messages")
    if isinstance(messages, list) and messages:
        user = messages[0].get("content") if isinstance(messages[0], dict) else None
        if user:
            return str(user)
    return str(doc.get("question") or "")


def doc_to_target(doc: dict[str, Any]) -> str:
    answer = doc.get("answer")
    if answer:
        return str(answer).strip()
    messages = doc.get("messages")
    if isinstance(messages, list) and messages:
        asst = messages[-1].get("content") if isinstance(messages[-1], dict) else None
        if asst:
            return str(asst).strip()
    return ""


def normalize_answer(text: str) -> str:
    """Casefold, collapse whitespace, strip currency marks and thousands separators."""
    value = text.casefold().replace("\u00a0", " ")
    value = value.replace("$", "").replace("€", "").replace("£", "")
    value = value.replace(",", "")
    value = re.sub(r"\s+", " ", value).strip().strip(" .;:")
    return value


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    pred = results[0] if results else ""
    gold = normalize_answer(doc_to_target(doc))
    guess = normalize_answer(pred)
    ok = bool(gold) and guess == gold
    return {"accuracy": float(ok)}
