"""Train/eval contamination: exact and 13-gram overlap between training rows and benchmark items.

Text is lowercased and split on word characters. A training row is a near duplicate of a
benchmark item when they share one 13-token window (an item shorter than that but at least
``MIN_ITEM_TOKENS`` long counts as one window), and an exact duplicate when it holds the
whole item. Pure Python: the callers load rows and benchmark sets.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

NGRAM = 13
MIN_ITEM_TOKENS = 8
# Benchmark columns tried in order for an item's text; with none, every string column joined.
ITEM_FIELDS = ("question", "problem", "query", "prompt", "input", "instruction", "text", "context", "passage")


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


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


class BenchmarkIndex:
    """N-gram windows of benchmark items, keyed back to (benchmark, item index)."""

    def __init__(self, n: int = NGRAM, min_tokens: int = MIN_ITEM_TOKENS) -> None:
        self.n = n
        self.min_tokens = min_tokens
        self._windows: dict[str, set[tuple[str, int]]] = {}
        self._items: dict[tuple[str, int], str] = {}
        self._lengths: set[int] = set()

    def add(self, benchmark: str, index: int, text: str) -> bool:
        """Index one item; False when it is too short to match reliably."""
        words = tokens(text)
        if len(words) < self.min_tokens:
            return False
        size = min(self.n, len(words))
        self._lengths.add(size)
        key = (benchmark, index)
        self._items[key] = " ".join(words)
        for start in range(len(words) - size + 1):
            self._windows.setdefault(" ".join(words[start:start + size]), set()).add(key)
        return True

    def __len__(self) -> int:
        return len(self._items)

    def match(self, text: str) -> list[tuple[str, int, str]]:
        """(benchmark, item index, "exact" | "near") for every item the text overlaps."""
        words = tokens(text)
        hits: set[tuple[str, int]] = set()
        for size in self._lengths:
            for start in range(len(words) - size + 1):
                hits |= self._windows.get(" ".join(words[start:start + size]), set())
        joined = f" {' '.join(words)} "
        return sorted(
            (benchmark, index, "exact" if f" {self._items[(benchmark, index)]} " in joined else "near")
            for benchmark, index in hits
        )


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
    return {"ngram": index.n, "items_indexed": len(index), "rows_checked": checked,
            "rows_exact": exact, "rows_near": near, "by_benchmark": by_benchmark, "examples": examples}
