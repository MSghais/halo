"""Strip instruction-like lines from fetched page text before it reaches a teacher prompt."""

from __future__ import annotations

import re

# Lines that try to steer the model when page text is pasted into a prompt.
_INSTRUCTION_LINE = re.compile(
    r"(?i)^\s*("
    r"ignore\s+(all\s+)?(previous|prior|above)\b|"
    r"disregard\s+(all\s+)?(previous|prior|above)\b|"
    r"you\s+are\b|"
    r"system\s*:|"
    r"</?system\b|"
    r"</?assistant\b|"
    r"</?tool\b|"
    r"\[/?INST\]|"
    r"<<SYS>>|"
    r"<\|im_start\|>|"
    r"<\|system\|>"
    r")"
)


def sanitize_markdown(text: str) -> str:
    """Drop lines that look like prompt injection; keep the rest of the page body."""
    if not text:
        return ""
    kept: list[str] = []
    for line in text.splitlines():
        if _INSTRUCTION_LINE.search(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()
