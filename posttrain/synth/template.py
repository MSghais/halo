"""Template-answer mode: WebInstruct physics (or an injected row iterator)."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Any

from posttrain.synth.check import check_template_answer
from posttrain.synth.config import SynthConfig
from posttrain.synth.log import log, log_check
from posttrain.synth.meta import flatten_meta_for_sidecar, stamp_seed_meta
from posttrain.synth.teachers import RoleClients, run_template_chain
from posttrain.synth.writer import RunWriter

PHYSICS_HUB = "TIGER-Lab/WebInstruct-verified"
PHYSICS_REVISION = "3e8a350b3a93"
PHYSICS_CATEGORY = "Physics"


def iter_physics_hub(*, n: int, seed: int = 0) -> Iterator[dict[str, Any]]:
    """Stream train-split Physics rows. Never reads the Hub test split."""
    from datasets import load_dataset

    log(f"loading {PHYSICS_HUB} train/{PHYSICS_CATEGORY} (stream, n={n}, seed={seed})")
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
        raw = {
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
        yield stamp_seed_meta(raw, domain="physics", mode="template")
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
    reject_reasons: Counter[str] = Counter()
    seed_i = 0
    for raw in stream:
        seed = stamp_seed_meta(dict(raw), domain=domain, mode="template")
        rid = seed["id"]
        question = seed["question"]
        gold = seed["gold"]
        source = seed.get("source") or {}
        meta = seed["meta"]
        seed_i += 1
        log(
            f"seed {seed_i}/{cfg.limits.n} {rid}: gold={gold!r} "
            f"topic={meta.get('topic')} difficulty={meta.get('difficulty')} "
            f"q={question[:80]!r}… samples≤{cfg.limits.samples}"
        )
        for sample_i in range(max(1, cfg.limits.samples)):
            log(f"{rid} sample={sample_i}: calling teacher {roles.specs['reasoning'].name}")
            assistant, teachers, phash = run_template_chain(roles, question=question, gold=gold)
            for t in teachers.values():
                teacher_names.add(t["name"])
            check = check_template_answer(assistant, gold)
            log_check(rid, sample_i, check, gold=gold)
            if not check["ok"]:
                reject_reasons[str(check.get("detail") or "reject")] += 1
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
                "question": question,
                "gold": gold,
                "assistant": assistant,
                **flatten_meta_for_sidecar(meta),
            }
            if check["ok"]:
                # Student train surface stays slim: id + messages only.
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
            log(f"{rid}: all {cfg.limits.samples} samples rejected")
    log(
        f"done domain={domain} kept={writer.kept} attempted={writer.attempted} "
        f"rejects={dict(reject_reasons.most_common(5))}"
    )
    return {
        "domain": domain,
        "mode": "template",
        "kept": writer.kept,
        "attempted": writer.attempted,
        "teachers": sorted(teacher_names),
        "reject_reasons": dict(reject_reasons),
        "source_note": f"{PHYSICS_HUB} train/{PHYSICS_CATEGORY} (Apache-2.0)",
    }


def seed_id_from_question(question: str) -> str:
    return "phys-" + hashlib.sha256(question.encode()).hexdigest()[:10]
