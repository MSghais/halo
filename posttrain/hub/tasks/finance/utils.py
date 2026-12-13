"""Scoring helpers for document-grounded finance filing lm-eval tasks.

The task prompt asks for reasoning then a line ``Answer: <value>``; only that final
answer is scored. Numeric golds match at the gold's own precision, yes/no golds on
the yes/no word, and every other gold by normalized exact match.
"""

from __future__ import annotations

import re
from typing import Any

_THINK = re.compile(r"(?is)^.*</think>")
_ANSWER = re.compile(r"(?i)\banswer\s*\**\s*:\s*\**")
_YES_NO = re.compile(r"\b(yes|no)\b")
_SCALES = {
    "thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mm": 1e6,
    "billion": 1e9, "b": 1e9, "bn": 1e9, "trillion": 1e12,
}
_NUMBER = re.compile(
    r"(?P<open>\(\s*)?(?P<sign>[-−])?\s*(?P<digits>\d+(?:\.\d+)?)\s*(?P<close>\))?"
    r"(?:\s*(?P<scale>thousand|million|billion|trillion|bn|mm|[kmb])\b)?"
)
# A numeric gold is one number, an optional unit of at most two words, and an optional
# parenthetical aside such as "(or 0%)".
_NUMERIC_GOLD = re.compile(
    r"[(]?\s*[-−]?\s*\d+(?:\.\d+)?\s*[)]?\s*%?\s*(?:[a-z]+(?:\s+[a-z]+)?)?\s*(?:\([^)]*\))?"
)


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
    value = text.casefold().replace(" ", " ")
    value = value.replace("$", "").replace("€", "").replace("£", "")
    value = value.replace(",", "")
    value = re.sub(r"\s+", " ", value).strip().strip(" .;:")
    return value


def extract_answer(prediction: str) -> tuple[str, bool]:
    """The first line after the last ``Answer:`` (thinking removed), and whether one was found."""
    text = _THINK.sub("", prediction)
    matches = list(_ANSWER.finditer(text))
    if not matches:
        return text.strip(), False
    tail = text[matches[-1].end():]
    line = next((part for part in tail.splitlines() if part.strip()), "")
    return line.strip().strip("*").strip(), True


def answer_kind(gold: str) -> str:
    """``yes_no``, ``numeric`` or ``text``, read from the normalized gold."""
    value = normalize_answer(gold)
    if re.match(r"(yes|no)\b", value):
        return "yes_no"
    if _NUMERIC_GOLD.fullmatch(value):
        return "numeric"
    return "text"


def _first_number(text: str) -> tuple[float, float, int] | None:
    """(signed value, scale multiplier, decimal places) of the first number in ``text``."""
    match = _NUMBER.search(text)
    if match is None:
        return None
    digits = match["digits"]
    value = float(digits)
    if match["sign"] or (match["open"] and match["close"]):
        value = -value
    scale = _SCALES.get(match["scale"] or "", 1.0)
    decimals = len(digits.partition(".")[2])
    return value, scale, decimals


def _numbers_match(gold: str, answer: str) -> bool:
    expected = _first_number(gold)
    found = _first_number(answer)
    if expected is None or found is None:
        return False
    gold_value, gold_scale, decimals = expected
    value, scale, _ = found
    tolerance = 0.5 * 10 ** -decimals + 1e-9
    # Filings state units in table headers, so either side may omit the scale word.
    candidates = (value * scale / gold_scale, value)
    return any(abs(candidate - gold_value) <= tolerance for candidate in candidates)


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    """lm-eval aggregates each returned metric only over its applicable examples."""
    gold = normalize_answer(doc_to_target(doc))
    answer, found = extract_answer(results[0] if results else "")
    guess = normalize_answer(answer)
    kind = answer_kind(gold)
    if not gold:
        ok = False
    elif kind == "yes_no":
        said = _YES_NO.search(guess)
        ok = said is not None and said.group(1) == _YES_NO.search(gold).group(1)
    elif kind == "numeric":
        ok = _numbers_match(gold, guess)
    else:
        ok = guess == gold
    return {"accuracy": float(ok), f"{kind}_accuracy": float(ok), "answer_found": float(found)}
