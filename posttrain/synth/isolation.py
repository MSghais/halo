"""Split synthetic examples by provenance and screen prompts against frozen holdouts."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from posttrain.datasets.contamination import BenchmarkIndex, tokens
from posttrain.synth.decontam import extract_row_text

_CVE = re.compile(r"\bcve-\d{4}-\d{4,}\b", re.IGNORECASE)
_IDENTIFIERS = {
    "source_group_id": "group",
    "incident_id": "incident",
    "cve_id": "cve",
    "cve_ids": "cve",
    "document_id": "document",
    "doc_id": "document",
    "problem_id": "problem",
    "original_id": "problem",
    "url": "url",
    "urls": "url",
    "sha256": "digest",
}


def _identity(seed: dict[str, Any]) -> tuple[str, set[str], list[str]]:
    if not isinstance(seed, dict):
        raise ValueError("Expected an object for source isolation")
    source = seed.get("source")
    if source is not None and not isinstance(source, dict):
        raise ValueError("Expected source metadata as an object")
    source = source or {}
    keys: set[str] = set()
    for field, kind in _IDENTIFIERS.items():
        for row in (seed, source):
            entry = row.get(field)
            if entry is None:
                continue
            for value in entry if isinstance(entry, list) else [entry]:
                if type(value) not in (str, int) or not str(value).strip():
                    raise ValueError(f"Invalid source identifier in {field}")
                text = str(value).strip().casefold()
                if kind == "url":
                    text = text.partition("#")[0].rstrip("/")
                if kind == "document" and source.get("url") and re.fullmatch(r"web_\d+", text):
                    continue  # Web seed indices restart for each query.
                keys.add(f"{kind}:{text}")
    prompts = []
    for text in (seed.get("original_question"), extract_row_text(seed)):
        if text is None:
            continue
        if not isinstance(text, str):
            raise ValueError("Expected question text for source isolation")
        keys.update(f"cve:{cve.casefold()}" for cve in _CVE.findall(text))
        normalized = " ".join(tokens(text))
        if normalized and normalized not in prompts:
            prompts.append(normalized)
    if not keys and not prompts:
        raise ValueError("Source isolation requires a question or source identifier")
    group = str(seed.get("source_group_id") or "").strip().casefold()
    if not group:
        identity = sorted(keys) if keys else [prompts[0]]
        group = hashlib.sha256("\0".join(identity).encode()).hexdigest()
    keys.add(f"group:{group}")
    return group, keys, prompts


def source_group(seed: dict[str, Any]) -> str:
    """Return a stable split key, using the original question for ungrouped problems."""
    return _identity(seed)[0]


class Isolation:
    """Check all shared source identifiers, including each member of multi-source rows."""

    def __init__(self, holdouts: list[dict[str, Any]]) -> None:
        if not holdouts:
            raise ValueError("Source isolation requires nonempty holdouts")
        self._keys: set[str] = set()
        self._questions: set[str] = set()
        self._index = BenchmarkIndex()
        self._short = BenchmarkIndex(n=3, min_tokens=6, min_coverage=0.5)
        for row in holdouts:
            _, keys, prompts = _identity(row)
            self._keys.update(keys)
            for prompt in prompts:
                if prompt in self._questions:
                    continue
                self._questions.add(prompt)
                self._index.add("holdout", len(self._questions), prompt)
                self._short.add("holdout", len(self._questions), prompt)

    def check(self, seed: dict[str, Any]) -> dict[str, Any]:
        """Check original and rewritten prompts without adding training rows to the holdout."""
        group, keys, prompts = _identity(seed)
        detail = ""
        if self._questions.intersection(prompts):
            detail = "exact_overlap"
        elif self._keys.intersection(keys):
            detail = "source_group_overlap"
        elif any(self._index.match(text) or self._short.match(text) for text in prompts):
            detail = "near_overlap"
        return {"ok": not detail, "detail": detail, "source_group_id": group}
