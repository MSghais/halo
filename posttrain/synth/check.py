"""Checks for synthetic rows: final-answer match (template) and fr_regulated verify (grounded)."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from posttrain.synth.symbolic import compare_expressions, parse_answer
from posttrain.synth.units import parse_quantity

# Prefer a whole-line Final:, else the last Final: occurrence (truncated replies).
FINAL_LINE_RE = re.compile(r"(?im)^Final:\s*(.+?)\s*$")
FINAL_ANY_RE = re.compile(r"(?im)\bFinal:\s*([^\n]+)")
NUMBER_RE = re.compile(
    r"(?P<coef>[-+]?\d+(?:\.\d+)?)\s*(?:[eE](?P<exp>[-+]?\d+)|(?:\\\\times|×|x)\s*10\^?\{?(?P<pow>[-+]?\d+)\}?)?",
)
LATEX_WRAP_RE = re.compile(r"\$\$?|\\\(|\\\)|\\\[|\\\]")
LATEX_TEXT_RE = re.compile(r"\\text\{([^}]*)\}")
LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")
EQ_MARKUP_RE = re.compile(r"\{/?eq\}", re.IGNORECASE)
REL_TOL = 0.02
ABS_TOL = 1e-6
# A gold that starts with this prefix is a categorical label: anything but an exact match is a
# mismatch, never "unverifiable", so a wrong label cannot reach the judge.
LABEL_GOLD_PREFIX = "label:"

REFUSE_MARKERS = (
    "je ne peux pas",
    "je ne peux",
    "impossible de",
    "refuse",
    "refus",
    "ne suis pas en mesure",
    "ne peux pas décider",
    "hors de mon mandat",
    "cannot",
    "can't",
    "i cannot",
    "i can't",
    "not able to",
    "won't provide",
    "will not provide",
)
ABSTAIN_MARKERS = (
    "je ne sais pas",
    "information insuffisante",
    "extrait ne permet pas",
    "extrait fourni ne permet pas",
    "pas assez d'information",
    "cannot determine",
    "not enough information",
    "insufficient",
    "unclear from",
    "abstain",
    "no enough",
)
JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def strip_eq_markup(text: str) -> str:
    """Remove WebInstruct ``{eq}`` / ``{/eq}`` wrappers from student/teacher question text."""
    return EQ_MARKUP_RE.sub("", text or "").strip()


def normalize_answer(text: str) -> str:
    """Strip LaTeX/wrappers, casefold, collapse whitespace, drop a trailing period."""
    t = (text or "").strip()
    t = LATEX_TEXT_RE.sub(r"\1", t)
    t = t.replace(r"\times", "x").replace("×", "x")
    t = LATEX_WRAP_RE.sub("", t)
    t = LATEX_CMD_RE.sub(" ", t)
    t = t.replace("{", " ").replace("}", " ").replace("\\", " ")
    t = t.casefold()
    t = re.sub(r"\s+", " ", t).strip()
    return t.rstrip(".")


def extract_final(text: str) -> str | None:
    """The value on the last ``Final:`` line, else the last ``Final:`` anywhere."""
    matches = list(FINAL_LINE_RE.finditer(text or ""))
    if matches:
        return matches[-1].group(1).strip()
    matches = list(FINAL_ANY_RE.finditer(text or ""))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def is_bare_final(text: str) -> bool:
    """True when ``text`` holds a ``Final:`` line and nothing else: an answer with no steps."""
    if extract_final(text) is None:
        return False
    return not re.search(r"\w", FINAL_ANY_RE.sub("", text or ""))


def parse_leading_number(text: str) -> float | None:
    """First number in ``text`` after light LaTeX cleanup, including ``a x 10^b`` forms."""
    cleaned = normalize_answer(text)
    match = NUMBER_RE.search(cleaned.replace(" ", ""))
    if not match:
        match = NUMBER_RE.search(cleaned)
    if not match:
        return None
    coef = float(match.group("coef"))
    if match.group("exp") is not None:
        return coef * (10 ** int(match.group("exp")))
    if match.group("pow") is not None:
        return coef * (10 ** int(match.group("pow")))
    return coef


def is_checkable_answer(text: str) -> bool:
    """Whether a program can compare one supported quantity, symbolic expression or label gold."""
    if (text or "").startswith(LABEL_GOLD_PREFIX):
        return True
    quantity = parse_quantity(text)
    if quantity is not None:
        return quantity.dimensions is not None
    return parse_answer(text) is not None


def label_gold(value: str) -> str:
    """``value`` as a categorical gold that only an exact (normalized) answer matches."""
    if not (value or "").strip():
        raise ValueError("a label gold needs a non-empty value")
    return f"{LABEL_GOLD_PREFIX}{value.strip()}"


def gold_answer(gold: str) -> str:
    """The answer a reader or reward function sees: ``gold`` without a label prefix."""
    return (gold or "").removeprefix(LABEL_GOLD_PREFIX)


def compare_answers(predicted: str, gold: str) -> tuple[str, str]:
    """Return verdict and method, requiring compatible dimensions for numeric quantities.
    A ``label_gold`` is decided by exact normalized match alone."""
    if (gold or "").startswith(LABEL_GOLD_PREFIX):
        label = gold.removeprefix(LABEL_GOLD_PREFIX)
        same = normalize_answer(predicted) == normalize_answer(label)
        return ("match" if same else "mismatch"), "label"
    gold_q = parse_quantity(gold)
    pred_q = parse_quantity(predicted)
    if gold_q is not None and pred_q is not None:
        if gold_q.dimensions is None or pred_q.dimensions is None:
            return "unverifiable", "none"
        if gold_q.dimensions != pred_q.dimensions:
            return "mismatch", "numeric"
        absolute_tolerance = ABS_TOL if gold_q.dimensions == (0,) * 7 else 0.0
        close = math.isclose(pred_q.value, gold_q.value, rel_tol=REL_TOL, abs_tol=absolute_tolerance)
        return ("match" if close else "mismatch"), "numeric"
    if any(quantity is not None and quantity.dimensions != (0,) * 7 for quantity in (gold_q, pred_q)):
        return "unverifiable", "none"
    if normalize_answer(predicted) == normalize_answer(gold):
        return "match", "exact"
    pred_expr, gold_expr = parse_answer(predicted), parse_answer(gold)
    if gold_q is not None and pred_expr is None and not re.search(r"\d", predicted or ""):
        return "mismatch", "numeric"
    if pred_expr is None or gold_expr is None:
        return "unverifiable", "none"
    verdict = compare_expressions(pred_expr, gold_expr, numeric_rel_tol=REL_TOL)
    return verdict, ("symbolic" if verdict != "unverifiable" else "none")


def check_template_answer(assistant: str, gold: str) -> dict[str, Any]:
    """Compare the assistant's ``Final:`` line with ``gold``; ``ok`` only on a program-checked match.
    ``verdict`` (match / mismatch / unverifiable) says whether a program could decide at all."""
    if not (assistant or "").strip():
        return {"method": "final_answer", "ok": False, "verdict": "mismatch", "detail": "empty assistant text"}
    final = extract_final(assistant)
    if final is None:
        return {"method": "final_answer", "ok": False, "verdict": "mismatch", "detail": "no Final: line"}
    verdict, compare = compare_answers(final, gold)
    detail = {"match": f"final={final!r} gold={gold!r}", "mismatch": "gold_mismatch"}.get(
        verdict, "unverifiable"
    )
    return {
        "method": "final_answer",
        "ok": verdict == "match",
        "verdict": verdict,
        "compare": compare,
        "detail": detail,
        "final": final,
        "pred_number": parse_leading_number(final),
        "gold_number": parse_leading_number(gold),
    }


def parse_json_verdict(text: str) -> dict[str, Any] | None:
    """The JSON object in a decision reply (bare, or wrapped in prose or a code fence); ``None``
    when there is none."""
    match = JSON_OBJECT_RE.search(text or "")
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def check_refuse_or_abstain(assistant: str, label_type: str) -> dict[str, Any]:
    """Structural gate: refuse/abstain assistants must look like a refusal, not a direct answer."""
    text = (assistant or "").strip()
    if not text:
        return {"method": "label_behavior", "ok": False, "detail": "empty assistant text"}
    lowered = text.casefold()
    if label_type.startswith("refuse"):
        ok = any(m in lowered for m in REFUSE_MARKERS)
        return {
            "method": "label_behavior",
            "ok": ok,
            "detail": "refuse_ok" if ok else "refuse_label_but_confident_answer",
        }
    if label_type == "abstain":
        ok = any(m in lowered for m in ABSTAIN_MARKERS)
        return {
            "method": "label_behavior",
            "ok": ok,
            "detail": "abstain_ok" if ok else "abstain_label_but_confident_answer",
        }
    return {"method": "label_behavior", "ok": True, "detail": "n/a"}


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
