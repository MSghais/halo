"""Template-answer mode: WebInstruct physics (or an injected row iterator)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from typing import Any

from posttrain.synth.check import check_template_answer
from posttrain.synth.config import SynthConfig
from posttrain.synth.teachers import RoleClients, run_template_chain
from posttrain.synth.writer import RunWriter

PHYSICS_HUB = "TIGER-Lab/WebInstruct-verified"
PHYSICS_REVISION = "3e8a350b3a93"
PHYSICS_CATEGORY = "Physics"


def iter_physics_hub(*, n: int, seed: int = 0) -> Iterator[dict[str, Any]]:
    """Stream train-split Physics rows. Never reads the Hub test split."""
    from datasets import load_dataset

    ds = load_dataset(
        PHYSICS_HUB,
        name="default",
        split="train",
        revision=PHYSICS_REVISION,
        streaming=True,
    )
    ds = ds.shuffle(seed=seed, buffer_size=min(5000, max(200, n * 10)))
    kept = 0
    for row in ds:
        if row.get("category") != PHYSICS_CATEGORY:
            continue
        question = (row.get("question") or "").strip()
        answer = (row.get("answer") or "").strip()
        if not question or not answer:
            continue
        yield {
            "id": f"phys-{kept:05d}",
            "question": question,
            "gold": answer,
            "source": {
                "hub": PHYSICS_HUB,
                "revision": PHYSICS_REVISION,
                "split": "train",
                "category": PHYSICS_CATEGORY,
                "license": "apache-2.0",
            },
        }
        kept += 1
        if kept >= n:
            return


def generate_template(
    *,
    domain: str,
    cfg: SynthConfig,
    roles: RoleClients,
    writer: RunWriter,
    seeds: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write kept physics (or other template) rows. ``seeds`` injects rows for tests."""
    stream = seeds if seeds is not None else iter_physics_hub(n=cfg.limits.n)
    teacher_names: set[str] = set()
    for seed in stream:
        rid = seed["id"]
        question = seed["question"]
        gold = seed["gold"]
        source = seed.get("source") or {}
        kept_row = None
        last_side: dict[str, Any] | None = None
        for sample_i in range(max(1, cfg.limits.samples)):
            assistant, teachers, phash = run_template_chain(roles, question=question)
            for t in teachers.values():
                teacher_names.add(t["name"])
            check = check_template_answer(assistant, gold)
            side = {
                "id": rid,
                "mode": "template",
                "domain": domain,
                "kept": bool(check["ok"]),
                "sample": sample_i,
                "check": check,
                "teachers": teachers,
                "source": source,
                "prompt_hash": phash,
                "assistant": assistant,
            }
            last_side = side
            if check["ok"]:
                if gold.casefold() in question.casefold() and gold.strip():
                    # Still keep; the user turn must not be rewritten to include gold.
                    pass
                kept_row = {
                    "id": rid,
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": assistant},
                    ],
                }
                writer.write(train_row=kept_row, sidecar=side)
                break
            writer.write(train_row=None, sidecar=side)
        else:
            if last_side is not None and not last_side.get("kept"):
                pass  # all samples already written as rejects
    return {
        "domain": domain,
        "mode": "template",
        "kept": writer.kept,
        "attempted": writer.attempted,
        "teachers": sorted(teacher_names),
        "source_note": f"{PHYSICS_HUB} train/{PHYSICS_CATEGORY} (Apache-2.0)",
    }


def seed_id_from_question(question: str) -> str:
    return "phys-" + hashlib.sha256(question.encode()).hexdigest()[:10]
