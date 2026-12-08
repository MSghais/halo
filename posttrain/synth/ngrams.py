"""13-gram helpers for synth decontamination (mirrors datasets/validate.py)."""

from __future__ import annotations

import re

NGRAM_N = 13


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def ngrams(text: str, n: int = NGRAM_N) -> set[str]:
    toks = normalize_text(text).split(" ")
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)
