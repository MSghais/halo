"""Template-answer mode: WebInstruct physics (or an injected row iterator)."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from datasets import load_dataset

from posttrain.synth.check import check_template_answer, strip_eq_markup
from posttrain.synth.config import SynthConfig
from posttrain.synth.export import read_jsonl
from posttrain.synth.log import log, log_check
from posttrain.synth.merge import user_fingerprint
from posttrain.synth.meta import flatten_meta_for_sidecar, resolve_template_source, stamp_seed_meta
from posttrain.synth.teachers import RoleClients, judge_reasoning_supports_final, run_template_chain
from posttrain.synth.writer import OUT_ROOT, RunWriter

# Back-compat aliases: values come from taxonomy physics.template_source.
_PHYSICS_SRC = resolve_template_source("physics")
PHYSICS_HUB = str(_PHYSICS_SRC["dataset"])
PHYSICS_REVISION = str(_PHYSICS_SRC.get("revision") or "")
PHYSICS_CATEGORY = str(_PHYSICS_SRC.get("category") or "Physics")


def seed_id_from_question(question: str, *, prefix: str = "phys") -> str:
    return f"{prefix}-" + hashlib.sha256(question.encode()).hexdigest()[:10]


def load_known_question_fingerprints(paths: Sequence[Path]) -> set[str]:
    """Question fingerprints already present in local/Hub sidecar or train files."""
    known: set[str] = set()
    for path in paths:
        if not path or not Path(path).is_file():
            continue
        for row in read_jsonl(Path(path)):
            known.add(user_fingerprint(row))
    return known


def snapshot_known_paths(out_dir: Path) -> list[Path]:
    """Copy existing train/sidecar before RunWriter truncates them; return readable paths."""
    out_dir = Path(out_dir)
    snapped: list[Path] = []
    for name in ("sidecar.jsonl", "train.jsonl"):
        src = out_dir / name
        if not src.is_file() or src.stat().st_size == 0:
            continue
        dest = out_dir / f".prev_{name}"
        dest.write_bytes(src.read_bytes())
        snapped.append(dest)
    return snapped


def iter_hub_dataset(
    *,
    dataset: str,
    config: str | None,
    split: str,
    revision: str | None,
    question_field: str,
    answer_field: str,
    category_field: str | None,
    category: str | None,
    source_license: str | None,
    domain: str,
    n: int,
    seed: int = 0,
    offset: int = 0,
    known: set[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream Hub rows mapped to ``question`` and ``gold`` seed fields."""
    log(f"loading {dataset} {config or ''}/{split} (stream, n={n}, seed={seed}, offset={offset})")
    load_args: dict[str, Any] = {"split": split, "streaming": True}
    if config:
        load_args["name"] = config
    if revision:
        load_args["revision"] = revision
    ds = load_dataset(dataset, **load_args)
    ds = ds.shuffle(seed=seed, buffer_size=min(5000, max(200, (n + offset) * 10)))
    kept = 0
    seen = 0
    checked_fields = False
    known = known or set()
    for row in ds:
        if not checked_fields:
            required_fields = {question_field, answer_field}
            if category_field:
                required_fields.add(category_field)
            missing_fields = required_fields - row.keys()
            if missing_fields:
                raise ValueError(
                    f"template dataset {dataset!r} rows lack fields "
                    f"{sorted(missing_fields)}; set the matching field flags"
                )
            checked_fields = True
        if category is not None and row.get(category_field or "") != category:
            continue
        question = strip_eq_markup(str(row.get(question_field) or "").strip())
        answer = str(row.get(answer_field) or "").strip()
        if not question or not answer:
            continue
        fp = user_fingerprint({"question": question})
        if fp in known:
            log(f"skip_known question fp={fp[:8]}…")
            continue
        seen += 1
        if seen <= offset:
            continue
        rid = seed_id_from_question(question, prefix=domain[:4])
        raw = {
            "id": rid,
            "question": question,
            "gold": answer,
            "source": {
                "hub": dataset,
                "config": config,
                "revision": revision,
                "split": split,
                "category_field": category_field,
                "category": category,
                "license": source_license,
            },
        }
        yield stamp_seed_meta(raw, domain=domain, mode="template")
        kept += 1
        if kept >= n:
            return


def iter_physics_hub(
    *, n: int, seed: int = 0, offset: int = 0, known: set[str] | None = None
) -> Iterator[dict[str, Any]]:
    """Stream the pinned Physics training rows used by the default template source."""
    src = resolve_template_source("physics")
    return iter_hub_dataset(
        **src,
        domain="physics",
        n=n,
        seed=seed,
        offset=offset,
        known=known,
    )


def _gate_template_sample(
    roles: RoleClients,
    *,
    question: str,
    gold: str,
    use_judge: bool,
) -> tuple[str, dict[str, dict[str, Any]], str, dict[str, Any], bool]:
    """Blind solve → compare with gold → one hint on a program-checked mismatch → LLM judge.

    An answer no program can compare with gold (``verdict == "unverifiable"``) is kept only on the
    judge's word, so with the judge off it is rejected."""
    teachers: dict[str, dict[str, Any]] = {}
    assistant, teachers, phash = run_template_chain(roles, question=question)
    check = check_template_answer(assistant, gold)
    hinted = False
    if check["verdict"] == "mismatch":
        log(f"blind mismatch ({check.get('detail')}); one hinted retry")
        assistant, teachers, phash = run_template_chain(roles, question=question, gold=gold)
        check = {**check_template_answer(assistant, gold), "hinted": True}
        hinted = True
        if check["verdict"] == "mismatch":
            return assistant, teachers, phash, {**check, "detail": "gold_mismatch"}, hinted
    if check["verdict"] == "unverifiable" and not use_judge:
        return assistant, teachers, phash, {**check, "detail": "unverifiable_no_judge"}, hinted
    if use_judge:
        judge = judge_reasoning_supports_final(roles, question=question, assistant=assistant)
        check = {**check, "judge": {k: v for k, v in judge.items() if k != "teacher"}}
        if judge.get("teacher"):
            teachers["judge"] = judge["teacher"]
        check["ok"] = bool(judge["ok"])
        if not judge["ok"]:
            check["detail"] = "judge_rejected"
    return assistant, teachers, phash, check, hinted


def generate_template(
    *,
    domain: str,
    cfg: SynthConfig,
    roles: RoleClients,
    writer: RunWriter,
    source: Mapping[str, Any] | None = None,
    seeds: Iterable[dict[str, Any]] | None = None,
    known_paths: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Write accepted template rows from a Hub source or injected seeds."""
    paths = list(known_paths or [])
    if not paths:
        paths = [writer.sidecar_path, writer.train_path, OUT_ROOT / domain / "sidecar.jsonl"]
    known = load_known_question_fingerprints(paths)
    resolved_source: Mapping[str, Any] | None = source
    if seeds is not None:
        stream: Iterable[dict[str, Any]] = seeds
    else:
        if resolved_source is None:
            resolved_source = resolve_template_source(domain)
        stream = iter_hub_dataset(
            **resolved_source,
            domain=domain,
            n=cfg.limits.n,
            seed=cfg.limits.seed,
            offset=cfg.limits.offset,
            known=known,
        )
    teacher_names: set[str] = set()
    reject_reasons: Counter[str] = Counter()
    seed_i = 0
    sample_all = bool(cfg.limits.sample_all)
    use_judge = bool(cfg.limits.judge)
    for raw in stream:
        seed = stamp_seed_meta(dict(raw), domain=domain, mode="template")
        question = strip_eq_markup(str(seed["question"]))
        gold = seed["gold"]
        seed["question"] = question
        rid = seed.get("id") or seed_id_from_question(question)
        seed["id"] = rid
        fp = user_fingerprint({"question": question})
        if fp in known:
            log(f"skip_known {rid}")
            continue
        row_source = seed.get("source") or {}
        meta = seed["meta"]
        seed_i += 1
        log(
            f"seed {seed_i}/{cfg.limits.n} {rid}: gold={gold!r} "
            f"topic={meta.get('topic')} difficulty={meta.get('difficulty')} "
            f"q={question[:80]!r}… samples≤{cfg.limits.samples} sample_all={sample_all}"
        )
        wrote_train = False
        for sample_i in range(max(1, cfg.limits.samples)):
            log(f"{rid} sample={sample_i}: calling teacher {roles.specs['reasoning'].name}")
            assistant, teachers, phash, check, hinted = _gate_template_sample(
                roles, question=question, gold=gold, use_judge=use_judge
            )
            for t in teachers.values():
                teacher_names.add(t["name"])
            log_check(rid, sample_i, check, gold=gold)
            if not check["ok"]:
                reject_reasons[str(check.get("detail") or "reject")] += 1
            side = {
                "id": rid,
                "mode": "template",
                "domain": domain,
                "kept": bool(check["ok"]),
                "hinted": hinted,
                "sample": sample_i,
                "check": check,
                "teachers": teachers,
                "source": row_source,
                "prompt_hash": phash,
                "question": question,
                "gold": gold,
                "assistant": assistant,
                **flatten_meta_for_sidecar(meta),
            }
            if check["ok"] and not wrote_train:
                kept_row = {
                    "id": rid,
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": assistant},
                    ],
                }
                writer.write(train_row=kept_row, sidecar=side)
                wrote_train = True
                known.add(fp)
                if not sample_all:
                    break
            else:
                writer.write(train_row=None, sidecar=side)
                if check["ok"] and sample_all:
                    # Extra kept samples for RL exports only (train already has first keep).
                    continue
        if not wrote_train:
            log(f"{rid}: all {cfg.limits.samples} samples rejected")
    if seeds is not None:
        source_note = f"injected seeds ({domain})"
    else:
        hub = (resolved_source or {}).get("dataset") or PHYSICS_HUB
        category = (resolved_source or {}).get("category") or domain
        license_note = (resolved_source or {}).get("source_license") or "unknown-license"
        source_note = f"{hub} train/{category} ({license_note})"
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
        "source_note": source_note,
    }
