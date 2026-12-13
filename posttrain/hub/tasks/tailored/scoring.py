"""Load and score the eval-only scenario packets."""

import json
import re
from pathlib import Path
from typing import Any

from datasets import Dataset

FIELDS = {"decision", "evidence", "result"}
THOUGHT = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def cases(domain: str, **_kwargs: Any) -> dict:
    path = Path(__file__).with_name("cases.jsonl")
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["domain"] == domain:
            # Arrow cannot infer a type for the heterogeneous result field.
            row["target"] = json.dumps(row["target"], ensure_ascii=False)
            docs.append(row)
    if not docs:
        raise ValueError(f"No tailored evaluation cases for {domain}")
    return {"test": Dataset.from_list(docs)}


def _unique_field_object(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON fields")
    return result


def _parse(text: str) -> dict | None:
    text = THOUGHT.sub("", text, count=1).strip()
    match = FENCE.fullmatch(text)
    try:
        answer = json.loads(match[1] if match else text, object_pairs_hook=_unique_field_object)
    except ValueError:
        return None
    if isinstance(answer, dict) and answer.keys() == FIELDS:
        return answer
    return None


def _matches(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return all(isinstance(item, str) for item in actual) and sorted(actual) == sorted(expected)
    return actual == expected


def process_results(doc: dict, results: list[str]) -> dict[str, float]:
    expected = json.loads(doc["target"])
    actual = _parse(results[0]) if results else None
    hits = {key: float(actual is not None and _matches(actual[key], expected[key])) for key in FIELDS}
    case_pass = float(all(hits.values()))
    return {
        "case_pass": case_pass,
        f"{doc['kind']}_pass": case_pass,
        "format_valid": float(actual is not None),
        "decision_accuracy": hits["decision"],
        "evidence_accuracy": hits["evidence"],
        "result_accuracy": hits["result"],
    }
