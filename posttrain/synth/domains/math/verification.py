"""Check math inputs and exact numeric references before a reasoning judge can accept a row."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from posttrain.synth.check import check_template_answer

_SCALAR = r"[+-]?(?:\d+/\d+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?\s*%?)"
_PAIR = re.compile(rf"({_SCALAR})\s*\(\s*({_SCALAR})\s*\)")
_MISSING_CONTEXT = re.compile(
    r"\b(?:figure|graph|diagram|table|chart|image)\s+(?:above|below|provided|shown|attached)\b"
    r"|\b(?:above|attached|following|given)\s+(?:figure|graph|diagram|table|chart|image)\b"
    r"|\b(?:previous (?:part|question|exercise)|as shown (?:above|below|in the figure))\b",
    re.IGNORECASE,
)


def incomplete_question(question: str) -> bool:
    """Identify references to unavailable material in text-only seeds."""
    if not question.strip():
        return True
    if _MISSING_CONTEXT.search(question) and not re.search(r"\\begin\{(?:array|tabular)\}|\|.*\|", question):
        return True
    if re.search(r"minimum[- ]variance portfolio", question, re.IGNORECASE):
        asks_weight = re.search(r"\b(?:proportion|weight|percentage|fraction|how much)\b", question, re.IGNORECASE)
        return bool(asks_weight and not re.search(r"\d|σ|ρ|\\sigma|\\rho", question))
    return False


def _plain(text: str) -> str:
    text = text.strip().replace("−", "-").replace(r"\%", "%").strip("$")
    text = re.sub(r"\\[dt]?frac\{([+-]?\d+)\}\{(\d+)\}", r"\1/\2", text)
    return re.sub(r"^[A-Za-z_]\w*\s*=\s*", "", text).strip().rstrip(".")


def _fraction(text: str) -> Fraction:
    value = Fraction(text.removesuffix("%").strip())
    return value / 100 if text.endswith("%") else value


def check_math_answer(assistant: str, gold: str, *, question: str) -> dict[str, Any]:
    """Require agreement of all scalar representations. Keep the symbolic gate for expressions."""
    check = check_template_answer(assistant, gold)
    if incomplete_question(question):
        return {**check, "ok": False, "verdict": "mismatch", "detail": "incomplete_question"}
    if not check.get("final"):
        return check
    reference = _plain(gold)
    final = _plain(check["final"])
    if not re.fullmatch(_SCALAR, reference):
        return check
    pair = _PAIR.fullmatch(final)
    if pair:
        values = pair.groups()
    elif re.fullmatch(_SCALAR, final):
        values = (final,)
    elif check["verdict"] == "unverifiable":
        # A scalar reference cannot be certified by grading an unrelated explanation.
        return {**check, "ok": False, "verdict": "mismatch", "detail": "unverified_scalar"}
    else:
        return check
    try:
        expected = _fraction(reference)
        ok = all(_fraction(value) == expected for value in values)
    except (ValueError, ZeroDivisionError):
        ok = False
    return {
        **check, "ok": ok, "compare": "rational",
        "verdict": "match" if ok else "mismatch",
        "detail": "exact_scalar_match" if ok else "gold_mismatch",
    }
