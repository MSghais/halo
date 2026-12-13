"""Numeric physics quantities with SI dimensions and explicit unit conversion."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Quantity:
    """A scalar in SI units; unknown units have no dimensions."""

    value: float
    dimensions: tuple[int, ...] | None


# Dimensions: mass, length, time, current, temperature, amount, luminous intensity.
_UNITS = {
    "kg": (1.0, (1, 0, 0, 0, 0, 0, 0)),
    "g": (0.001, (1, 0, 0, 0, 0, 0, 0)),
    "m": (1.0, (0, 1, 0, 0, 0, 0, 0)),
    "s": (1.0, (0, 0, 1, 0, 0, 0, 0)),
    "A": (1.0, (0, 0, 0, 1, 0, 0, 0)),
    "K": (1.0, (0, 0, 0, 0, 1, 0, 0)),
    "mol": (1.0, (0, 0, 0, 0, 0, 1, 0)),
    "cd": (1.0, (0, 0, 0, 0, 0, 0, 1)),
    "Hz": (1.0, (0, 0, -1, 0, 0, 0, 0)),
    "N": (1.0, (1, 1, -2, 0, 0, 0, 0)),
    "Pa": (1.0, (1, -1, -2, 0, 0, 0, 0)),
    "J": (1.0, (1, 2, -2, 0, 0, 0, 0)),
    "W": (1.0, (1, 2, -3, 0, 0, 0, 0)),
    "C": (1.0, (0, 0, 1, 1, 0, 0, 0)),
    "V": (1.0, (1, 2, -3, -1, 0, 0, 0)),
    "F": (1.0, (-1, -2, 4, 2, 0, 0, 0)),
    "Ω": (1.0, (1, 2, -3, -2, 0, 0, 0)),
    "ohm": (1.0, (1, 2, -3, -2, 0, 0, 0)),
    "T": (1.0, (1, 0, -2, -1, 0, 0, 0)),
    "Wb": (1.0, (1, 2, -2, -1, 0, 0, 0)),
    "H": (1.0, (1, 2, -2, -2, 0, 0, 0)),
    "rad": (1.0, (0, 0, 0, 0, 0, 0, 0)),
    "deg": (math.pi / 180, (0, 0, 0, 0, 0, 0, 0)),
    "°": (math.pi / 180, (0, 0, 0, 0, 0, 0, 0)),
    "min": (60.0, (0, 0, 1, 0, 0, 0, 0)),
    "h": (3600.0, (0, 0, 1, 0, 0, 0, 0)),
    "eV": (1.602176634e-19, (1, 2, -2, 0, 0, 0, 0)),
    "L": (0.001, (0, 3, 0, 0, 0, 0, 0)),
    "%": (0.01, (0, 0, 0, 0, 0, 0, 0)),
    "1": (1.0, (0, 0, 0, 0, 0, 0, 0)),
}
_PREFIXES = {"Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12, "G": 1e9,
             "M": 1e6, "k": 1e3, "h": 1e2, "da": 1e1, "d": 1e-1, "c": 1e-2,
             "m": 1e-3, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "n": 1e-9, "p": 1e-12,
             "f": 1e-15, "a": 1e-18}
_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_SCIENTIFIC = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*[*x]\s*10\s*\^\s*([+-]?\d+)")
_UNIT_TOKEN = re.compile(r"[A-Za-zµμΩ°%]+|1|\*\*|[*/()^]|[+-]?\d+")
_SYMBOLS = frozenset({"x", "y", "z", "n", "k", "t", "i", "j", "pi"})
_UNIT_WORDS = {
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "second": "s", "seconds": "s", "kilogram": "kg", "kilograms": "kg",
    "newton": "N", "newtons": "N", "joule": "J", "joules": "J",
    "watt": "W", "watts": "W", "ampere": "A", "amperes": "A",
}


def _unit(name: str) -> tuple[float, tuple[int, ...]]:
    name = _UNIT_WORDS.get(name, name)
    if name in _UNITS:
        return _UNITS[name]
    for prefix in sorted(_PREFIXES, key=len, reverse=True):
        base = name.removeprefix(prefix)
        if base != name and base in _UNITS and base not in {"kg", "min", "h", "1", "%", "deg", "°"}:
            scale, dimensions = _UNITS[base]
            return scale * _PREFIXES[prefix], dimensions
    raise ValueError("unsupported unit")


def _unit_expression(text: str) -> tuple[float, tuple[int, ...]]:
    tokens = _UNIT_TOKEN.findall(text)
    if "".join(tokens) != re.sub(r"\s+", "", text):
        raise ValueError("unsupported unit syntax")
    index = 0

    def factor() -> tuple[float, tuple[int, ...]]:
        nonlocal index
        if index >= len(tokens):
            raise ValueError("missing unit")
        token = tokens[index]
        index += 1
        if token == "(":
            scale, dimensions = product()
            if index >= len(tokens) or tokens[index] != ")":
                raise ValueError("unbalanced unit")
            index += 1
        else:
            scale, dimensions = _unit(token)
        if index < len(tokens) and tokens[index] in {"^", "**"}:
            index += 1
            if index >= len(tokens) or not re.fullmatch(r"[+-]?\d+", tokens[index]):
                raise ValueError("unit exponent must be an integer")
            power = int(tokens[index])
            if abs(power) > 12:
                raise ValueError("unit exponent outside supported range")
            index += 1
            scale = scale ** power
            dimensions = tuple(value * power for value in dimensions)
        return scale, dimensions

    def product() -> tuple[float, tuple[int, ...]]:
        nonlocal index
        scale, dimensions = factor()
        while index < len(tokens) and tokens[index] != ")":
            operator = tokens[index]
            if operator in {"*", "/"}:
                index += 1
            else:
                operator = "*"
            right_scale, right_dimensions = factor()
            sign = -1 if operator == "/" else 1
            scale *= right_scale ** sign
            dimensions = tuple(left + sign * right for left, right in zip(dimensions, right_dimensions, strict=True))
        return scale, dimensions

    result = product()
    if index != len(tokens):
        raise ValueError("unexpected unit token")
    return result


def parse_quantity(text: str) -> Quantity | None:
    """Parse one number with optional units, preserving case; expressions return None.

    Unsupported unit syntax returns a quantity with unknown dimensions, so it cannot
    fall through to a symbolic comparison that discards or reinterprets its units.
    """
    cleaned = re.sub(r"\\(?:text|mathrm|operatorname|boxed)\s*\{", " ", text.strip())
    cleaned = re.sub(r"\$\$?|\\[()[\]]", "", cleaned)
    cleaned = cleaned.replace("−", "-").replace("×", "*").replace("·", "*")
    cleaned = cleaned.replace(r"\times", "*").replace(r"\cdot", "*").replace(r"\Omega", "Ω")
    cleaned = cleaned.replace(r"\mu", "µ").replace("{", "").replace("}", "")
    cleaned = re.sub(r"\\[,;! ]", " ", cleaned).strip().rstrip(".")
    cleaned = _SCIENTIFIC.sub(r"\1e\2", cleaned)
    cleaned = re.sub(r"^[A-Za-z_]\w*\s*(?:=|≈)\s*", "", cleaned)
    match = _NUMBER.match(cleaned)
    if not match:
        return None
    tail = cleaned[match.end():].strip()
    if (tail in _SYMBOLS or tail.startswith(("+", "-"))
            or re.search(r"π|\\pi|\b(?:sin|cos|tan|log|ln|sqrt|exp)\b", tail)
            or (tail and tail[0] in "*/^" and re.search(r"\d|pi", tail))):
        return None
    # Numeric algebra such as 1088*pi/15 must retain the symbolic comparator.
    if not tail:
        value = float(match.group())
        return Quantity(value, _UNITS["1"][1] if math.isfinite(value) else None)
    try:
        scale, dimensions = _unit_expression(tail)
    except (ValueError, OverflowError, ZeroDivisionError):
        return Quantity(float(match.group()), None)
    value = float(match.group()) * scale
    return Quantity(value, dimensions) if math.isfinite(value) else Quantity(value, None)
