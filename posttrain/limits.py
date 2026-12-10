"""Dataset row limits shared by local and Modal commands."""

from __future__ import annotations


def parse_row_limit(value: str | int) -> int:
    """Return a nonnegative row count; ``full`` and ``0`` mean unlimited.

    Raises ValueError for negative counts, fractions, booleans or other values.
    """
    if isinstance(value, bool):
        raise ValueError("row limit must be a nonnegative integer or 'full'")
    text = str(value)
    if text == "full":
        return 0
    if not text.isascii() or not text.isdecimal():
        raise ValueError("row limit must be a nonnegative integer or 'full'")
    return int(text)
