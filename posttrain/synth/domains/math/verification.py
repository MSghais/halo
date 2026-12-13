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


def _matrix(text: str) -> list[list[Fraction]] | None:
    """Parse a rectangular rational array with an optional scalar multiplier."""
    compact = re.sub(r"\s+", "", text)
    scale_pattern = rf"(?:(\({_SCALAR}\)|{_SCALAR})\*?)?"
    plain = re.fullmatch(scale_pattern + r"\[\[(.*?)\]\]", compact)
    if plain:
        scale = plain.group(1)
        rows = [row.split(",") for row in plain.group(2).split("],[")]
    else:
        array = re.fullmatch(
            scale_pattern + r"(\\left\()?\\begin\{array\}\{[clr]+\}(.*?)\\end\{array\}(?(2)\\right\))",
            compact,
        )
        if not array:
            return None
        scale = array.group(1)
        rows = [row.split("&") for row in array.group(3).removesuffix(r"\\").split(r"\\")]
    if len({len(row) for row in rows}) != 1 or any(
        not re.fullmatch(_SCALAR, cell) for row in rows for cell in row
    ):
        return None
    try:
        multiplier = _fraction(scale.strip("()")) if scale else Fraction(1)
        return [[multiplier * _fraction(cell) for cell in row] for row in rows]
    except (ValueError, ZeroDivisionError):
        return None


def check_math_answer(assistant: str, gold: str, *, question: str) -> dict[str, Any]:
    """Require agreement of all scalar representations. Keep the symbolic gate for expressions."""
    check = check_template_answer(assistant, gold)
    if incomplete_question(question):
        return {**check, "ok": False, "verdict": "mismatch", "detail": "incomplete_question"}
    if not check.get("final"):
        return check
    reference = _plain(gold)
    final = _plain(check["final"])
    matrix = _matrix(reference)
    if matrix is not None:
        ok = _matrix(final) == matrix
        return {
            **check, "ok": ok, "compare": "rational_matrix",
            "verdict": "match" if ok else "mismatch",
            "detail": "matrix_match" if ok else "matrix_mismatch",
        }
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
