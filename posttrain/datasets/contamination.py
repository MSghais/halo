"""Train/eval contamination: exact and 13-gram overlap between training rows and benchmark items.

Text is lowercased, stripped of Asymptote drawing code and split on word characters. A
training row is a near duplicate of a benchmark item when it holds at least ``MIN_COVERAGE``
of the item's 13-token windows (an item shorter than that but at least ``MIN_ITEM_TOKENS``
long is one window), and an exact duplicate when it holds the whole item. Pure Python: the
callers load rows and benchmark sets.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

NGRAM = 13
MIN_ITEM_TOKENS = 8
# One stock phrase ("m and n are relatively prime positive integers") covers a few percent
# of an item; a reworded template with new names and numbers covers about a third.
MIN_COVERAGE = 0.1
# Benchmark columns tried in order for an item's text; with none, every string column joined.
ITEM_FIELDS = ("question", "problem", "query", "prompt", "input", "instruction", "text", "context", "passage")


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", re.sub(r"\[asy\].*?\[/asy\]", " ", text, flags=re.S).lower())


def item_text(row: dict) -> str:
    """The prompt text of one benchmark row."""
    for name in ITEM_FIELDS:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value
    return " ".join(value for value in row.values() if isinstance(value, str))


def row_text(row: dict) -> str:
    """Every turn of a ``{"messages": [...]}`` training row."""
    return "\n".join(m.get("content") or "" for m in row.get("messages") or [])


def _windows(words: list[str], size: int) -> set[str]:
    return {" ".join(words[start:start + size]) for start in range(len(words) - size + 1)}


class BenchmarkIndex:
    """N-gram windows of benchmark items, keyed back to (benchmark, item index)."""

    def __init__(self, n: int = NGRAM, min_tokens: int = MIN_ITEM_TOKENS, min_coverage: float = MIN_COVERAGE) -> None:
        self.n = n
        self.min_tokens = min_tokens
        self.min_coverage = min_coverage
        self._windows: dict[str, set[tuple[str, int]]] = {}
        self._items: dict[tuple[str, int], tuple[str, int]] = {}
        self._lengths: set[int] = set()

    def add(self, benchmark: str, index: int, text: str) -> bool:
        """Index one item; False when it is too short to match reliably."""
        words = tokens(text)
        if len(words) < self.min_tokens:
            return False
        size = min(self.n, len(words))
        self._lengths.add(size)
        key = (benchmark, index)
        windows = _windows(words, size)
        self._items[key] = (" ".join(words), len(windows))
        for window in windows:
            self._windows.setdefault(window, set()).add(key)
        return True

    def __len__(self) -> int:
        return len(self._items)

    def match(self, text: str) -> list[tuple[str, int, str]]:
        """(benchmark, item index, "exact" | "near") for every item the text overlaps enough."""
        words = tokens(text)
        shared: Counter[tuple[str, int]] = Counter()
        for size in self._lengths:
            for window in _windows(words, size):
                shared.update(self._windows.get(window, ()))
        joined = f" {' '.join(words)} "
        hits = []
        for key, count in shared.items():
            item, total = self._items[key]
            if f" {item} " in joined:
                hits.append((*key, "exact"))
            elif count / total >= self.min_coverage:
                hits.append((*key, "near"))
        return sorted(hits)


def overlap_report(index: BenchmarkIndex, rows: Iterable[dict], max_examples: int = 10) -> dict:
    """Counts of training rows that overlap any indexed item, per kind and per benchmark, with examples."""
    checked = exact = near = 0
    by_benchmark: dict[str, int] = {}
    examples: list[dict] = []
    for position, row in enumerate(rows):
        checked += 1
        hits = index.match(row_text(row))
        if not hits:
            continue
        if any(kind == "exact" for _, _, kind in hits):
            exact += 1
        else:
            near += 1
        for benchmark in {benchmark for benchmark, _, _ in hits}:
            by_benchmark[benchmark] = by_benchmark.get(benchmark, 0) + 1
        if len(examples) < max_examples:
            benchmark, item, kind = hits[0]
            examples.append({"row": position, "source": row.get("source"), "benchmark": benchmark,
                             "item": item, "kind": kind})
    return {"ngram": index.n, "min_coverage": index.min_coverage, "items_indexed": len(index),
            "rows_checked": checked, "rows_exact": exact, "rows_near": near,
            "by_benchmark": by_benchmark, "examples": examples}
