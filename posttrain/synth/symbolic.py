"""Symbolic answer equivalence: parse a plain-text or LaTeX final answer into sympy and compare."""

from __future__ import annotations

import math
import random
import re
from tokenize import TokenError

import sympy
from sympy.core.function import AppliedUndef
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    split_symbols,
    standard_transformations,
)

MAX_ANSWER_CHARS = 400
SAMPLE_POINTS = 4
SYMBOLIC_REL_TOL = 1e-6

_TRANSFORMS = standard_transformations + (split_symbols, implicit_multiplication_application, convert_xor)
_LOCAL_NAMES = {"ln": sympy.log, "e": sympy.E, "i": sympy.I, "pi": sympy.pi, "oo": sympy.oo}
_KNOWN_WORDS = frozenset(
    {"sin", "cos", "tan", "sec", "csc", "cot", "arcsin", "arccos", "arctan", "asin", "acos",
     "atan", "sinh", "cosh", "tanh", "ln", "log", "exp", "sqrt", "pi", "oo", "abs"}
)
_LATEX_SUBS = (
    (re.compile(r"\\(?:left|right|displaystyle|mathrm|mathcal|mathbf|operatorname)\b"), ""),
    (re.compile(r"\\[,;:! ]"), " "),
    (re.compile(r"\\(?:cdot|times)\b|×|·"), "*"),
    (re.compile(r"\\pi\b|π"), "pi"),
    (re.compile(r"\\infty\b|∞"), "oo"),
    (re.compile(r"√"), "sqrt"),
    (re.compile(r"−"), "-"),
    (re.compile(r"\\([a-zA-Z]+)"), r"\1"),
)
_FRAC_RE = re.compile(r"\\[dt]?frac\s*")
_NTH_ROOT_RE = re.compile(r"\\sqrt\[([^\]]*)\]")
_NTH_ROOT_CMD_RE = re.compile(r"\\nthroot")
_WRAP_RE = re.compile(r"\$\$?|\\\(|\\\)|\\\[|\\\]")
_TEXT_RE = re.compile(r"\\text\{([^{}]*)\}")
_CONDITION_RE = re.compile(r";|\s(?:for|where|when|if|otherwise|with)\b", re.IGNORECASE)
_RELATION_RE = re.compile(r"<|>|≤|≥|≠|\\le|\\ge|\\ne")
# Python syntax parse_expr would evaluate beyond arithmetic: attribute access, dunders, lambdas.
_UNSAFE_RE = re.compile(r"__|\.[A-Za-z_]|\blambda\b|[\[\]{}\"'`:@!#$&|\\]")
_ALLOWED_RE = re.compile(r"^[A-Za-z0-9_+\-*/^().,\s]+$")
_WORD_RE = re.compile(r"(?<![A-Za-z0-9_^])[A-Za-z]{2,}(?![A-Za-z0-9_(^])")


def _group_end(text: str, start: int) -> int:
    """Index just past the balanced ``(...)`` group opening at ``start``, or -1."""
    depth = 0
    for i in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        if depth == 0:
            return i + 1
    return -1


def _rewrite_two_arg(text: str, command: re.Pattern[str], template: str) -> str:
    """Rewrite ``command(A)(B)`` as ``template`` with A, B filled; leaves malformed uses alone."""
    out = text
    for _ in range(MAX_ANSWER_CHARS):
        m = command.search(out)
        if not m:
            break
        a_start = m.end()
        a_end = _group_end(out, a_start) if out[a_start:a_start + 1] == "(" else -1
        b_end = _group_end(out, a_end) if a_end != -1 and out[a_end:a_end + 1] == "(" else -1
        if b_end == -1:
            break
        a, b = out[a_start + 1:a_end - 1], out[a_end + 1:b_end - 1]
        out = out[: m.start()] + template.format(a=a, b=b) + out[b_end:]
    return out


def _latex_to_text(text: str) -> str:
    t = _WRAP_RE.sub("", text)
    t = _TEXT_RE.sub(r" \1 ", t)
    t = t.replace("\\{", "(").replace("\\}", ")").replace("{", "(").replace("}", ")")
    t = _NTH_ROOT_RE.sub(r"\\nthroot(\1)", t)
    t = _rewrite_two_arg(t, _FRAC_RE, "(({a})/({b}))")
    t = _rewrite_two_arg(t, _NTH_ROOT_CMD_RE, "(({b})**(1/({a})))")
    for pattern, repl in _LATEX_SUBS:
        t = pattern.sub(repl, t)
    return t


def _balanced(text: str) -> bool:
    depth = 0
    for ch in text:
        depth += {"(": 1, ")": -1}.get(ch, 0)
        if depth < 0:
            return False
    return depth == 0


def _answer_expression(text: str) -> str | None:
    """The expression an answer states: right side of its last '=', before any condition clause."""
    t = _latex_to_text(text or "").strip()
    if not t or len(t) > MAX_ANSWER_CHARS:
        return None
    t = _CONDITION_RE.split(t, maxsplit=1)[0]
    if _RELATION_RE.search(t):
        return None
    t = t.replace("≈", "=").rsplit("=", 1)[-1]
    t = t.strip().rstrip(".").strip()
    # Trailing unit words ("cubic units", "radians") carry no value for a symbolic answer.
    while True:
        tail = re.search(r"\s+([A-Za-z]{2,})\s*$", t)
        if not tail or tail.group(1).lower() in _KNOWN_WORDS:
            break
        t = t[: tail.start()].rstrip()
    if not t or not _ALLOWED_RE.match(t) or _UNSAFE_RE.search(t) or not _balanced(t):
        return None
    if any(w.lower() not in _KNOWN_WORDS for w in _WORD_RE.findall(t)):
        return None  # prose, not an expression
    return t


def parse_answer(text: str) -> sympy.Expr | None:
    """A sympy expression for an answer, or None when it is not a single parseable expression."""
    expr_text = _answer_expression(text)
    if expr_text is None:
        return None
    try:
        expr = parse_expr(expr_text, local_dict=dict(_LOCAL_NAMES), transformations=_TRANSFORMS)
    except (SyntaxError, TypeError, ValueError, AttributeError, IndexError, sympy.SympifyError, TokenError):
        return None
    return expr if isinstance(expr, sympy.Expr) else None


def _close(a: complex, b: complex, rel_tol: float) -> bool:
    return abs(a - b) <= rel_tol * max(1.0, abs(a), abs(b))


def _evaluate(expr: sympy.Expr, point: dict[sympy.Symbol, float]) -> complex | None:
    try:
        value = complex(expr.subs(point).evalf())
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        return None
    return value


def compare_expressions(pred: sympy.Expr, gold: sympy.Expr, *, numeric_rel_tol: float) -> str:
    """'match', 'mismatch' or 'unverifiable'. Constants compare within ``numeric_rel_tol``;
    expressions compare at random points, then by ``simplify`` when no point evaluates."""
    if pred.atoms(AppliedUndef) or gold.atoms(AppliedUndef):
        try:
            return "match" if sympy.simplify(pred - gold) == 0 else "unverifiable"
        except (TypeError, ValueError, RecursionError):
            return "unverifiable"
    symbols = sorted(pred.free_symbols | gold.free_symbols, key=lambda s: s.name)
    if not symbols:
        a, b = _evaluate(pred, {}), _evaluate(gold, {})
        if a is None or b is None:
            return "unverifiable"
        return "match" if _close(a, b, numeric_rel_tol) else "mismatch"
    rng = random.Random(0)
    evaluated = 0
    for _ in range(SAMPLE_POINTS * 3):
        point = {s: rng.uniform(0.3, 2.7) for s in symbols}
        a, b = _evaluate(pred, point), _evaluate(gold, point)
        if a is None or b is None:
            continue
        if not _close(a, b, SYMBOLIC_REL_TOL):
            return "mismatch"
        evaluated += 1
        if evaluated >= SAMPLE_POINTS:
            return "match"
    try:
        return "match" if sympy.simplify(pred - gold) == 0 else "unverifiable"
    except (TypeError, ValueError, RecursionError):
        return "unverifiable"

