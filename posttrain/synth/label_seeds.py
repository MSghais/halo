"""Seeds whose gold is a categorical label read from a catalog record: the seed shape, lettered
options, and the round-robin that mixes task kinds into one run."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from posttrain.synth.check import label_gold

LETTERS = "ABCD"
_EXHAUSTED = object()


def final_line(shape: str) -> str:
    """The answer-format instruction every label seed ends with."""
    return f"End with exactly one line: Final: {shape}"


def clip(text: str, limit: int) -> str:
    """``text`` cut at a word boundary to at most ``limit`` characters."""
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def lettered_options(truth: str, distractors: Sequence[str], rng: random.Random) -> tuple[str, str]:
    """Four shuffled options as ``A. …`` lines and the letter of ``truth``. Raises ValueError
    unless there are exactly three distinct distractors, none equal to ``truth``."""
    if len(set(distractors)) != len(LETTERS) - 1 or truth in distractors:
        raise ValueError("need three distinct distractors that differ from the answer")
    options = [truth, *distractors]
    rng.shuffle(options)
    listing = "\n".join(f"{LETTERS[i]}. {option}" for i, option in enumerate(options))
    return listing, LETTERS[options.index(truth)]


def label_seed(
    prefix: str,
    task: str,
    question: str,
    gold: str,
    *,
    source: Mapping[str, Any],
    difficulty: str,
    answer_type: str,
) -> dict[str, Any]:
    """A template-mode seed whose ``gold`` only an exact answer matches."""
    digest = hashlib.sha256(question.encode()).hexdigest()[:10]
    return {
        "id": f"{prefix}-{task}-{digest}",
        "question": question,
        "gold": label_gold(gold),
        "topic": task,
        "task_type": "worked_solution",
        "difficulty": difficulty,
        "answer_type": answer_type,
        "source": dict(source),
    }


def take_in_turn(
    streams: Mapping[str, Iterator[dict[str, Any] | None]],
    *,
    n: int,
    tasks: Sequence[str],
    known_tasks: Sequence[str],
) -> list[dict[str, Any]]:
    """Up to ``n`` seeds, one task kind at a time. A stream yields None for a record it cannot
    use; a kind that yields nothing usable within its budget is dropped. Raises ValueError on a
    task kind outside ``known_tasks``."""
    unknown = sorted(set(tasks) - set(known_tasks))
    if unknown:
        raise ValueError(f"unknown task kinds {unknown}; choose from {list(known_tasks)}")
    active = [t for t in known_tasks if t in tasks]
    attempts = dict.fromkeys(active, 0)
    budget = max(4 * n, 50)
    seeds: list[dict[str, Any]] = []
    seen: set[str] = set()
    while len(seeds) < n and active:
        for task in list(active):
            built = None
            while built is None and attempts[task] < budget:
                attempts[task] += 1
                item = next(streams[task], _EXHAUSTED)
                if item is _EXHAUSTED:
                    break
                built = item
            if built is None:
                active.remove(task)
                continue
            if built["id"] in seen:
                continue
            seen.add(built["id"])
            seeds.append(built)
            if len(seeds) >= n:
                break
    return seeds
