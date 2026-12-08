"""Checks for synthetic rows: final-answer match (template) and fr_regulated verify (grounded)."""

from __future__ import annotations

import re
from typing import Any

FINAL_RE = re.compile(r"(?im)^Final:\s*(.+?)\s*$")


def normalize_answer(text: str) -> str:
    """Strip, casefold, collapse whitespace, drop a trailing period."""
    t = (text or "").strip().casefold()
    t = re.sub(r"\s+", " ", t)
    return t.rstrip(".")


def extract_final(text: str) -> str | None:
    """The value on the last ``Final:`` line, else None."""
    matches = list(FINAL_RE.finditer(text or ""))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def answers_match(predicted: str, gold: str) -> bool:
    return normalize_answer(predicted) == normalize_answer(gold)


def check_template_answer(assistant: str, gold: str) -> dict[str, Any]:
    """Pass when the assistant's ``Final:`` line matches ``gold``."""
    final = extract_final(assistant)
    if final is None:
        return {"method": "final_answer", "ok": False, "detail": "no Final: line"}
    ok = answers_match(final, gold)
    return {
        "method": "final_answer",
        "ok": ok,
        "detail": f"final={final!r} gold={gold!r}",
        "final": final,
    }


def assemble_assistant(*, reasoning: str, answer_line: str | None, split: bool) -> str:
    """Student content: reasoning alone, or reasoning plus a ``Final:`` line from the answer role."""
    reasoning = (reasoning or "").rstrip()
    if not split:
        return reasoning
    line = (answer_line or "").strip()
    if line and not line.lower().startswith("final:"):
        line = f"Final: {line}"
    if not reasoning:
        return line
    if not line:
        return reasoning
    return f"{reasoning}\n\n{line}"
