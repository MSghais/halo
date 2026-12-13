"""Template-answer mode: stream a Hub Q/A source into seed rows."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from datasets import load_dataset

from posttrain.datasets.harbor import HARBOR_BUNDLE as _HARBOR_BUNDLE
from posttrain.datasets.harbor import VULN_REPRODUCTION_POOLS as _VULN_REPRODUCTION_POOLS
from posttrain.datasets.harbor import build_harbor_bundle_reader as _build_harbor_bundle_reader
from posttrain.datasets.harbor import read_harbor_instruction as read_harbor_instruction
from posttrain.datasets.harbor import row_excluded_from_train as _row_excluded_from_train
from posttrain.datasets.prepare import require_publishable_license
from posttrain.synth.check import strip_eq_markup
from posttrain.synth.config import SynthConfig
from posttrain.synth.controller import gate_template_fanout, gate_template_row
from posttrain.synth.decontam import EvalCorpus, check_question_contamination
from posttrain.synth.domains.cyber.controls import check_control_explanation
from posttrain.synth.domains.math.verification import incomplete_question
from posttrain.synth.export import read_jsonl
from posttrain.synth.lengths import TrainingTokenBudget
from posttrain.synth.log import log, log_check
from posttrain.synth.merge import user_fingerprint
from posttrain.synth.meta import flatten_meta_for_sidecar, resolve_template_source, stamp_seed_meta
from posttrain.synth.teachers import ClientFactory, RoleClients
from posttrain.synth.writer import OUT_ROOT, RunWriter

# Back-compat aliases: values come from taxonomy physics.template_source.
_PHYSICS_SRC = resolve_template_source("physics")
PHYSICS_HUB = str(_PHYSICS_SRC["dataset"])
PHYSICS_REVISION = str(_PHYSICS_SRC.get("revision") or "")
PHYSICS_CATEGORY = str(_PHYSICS_SRC.get("category") or "Physics")


def build_harbor_bundle_reader(
    dataset: str, revision: str | None
) -> Callable[[str], str | None]:
    """Read ``tasks_new/<task_id>.tar.gz`` from a dataset repo. Missing ids return None."""
    return _build_harbor_bundle_reader(dataset, revision, log=log)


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
    answer_field: str | None,
    category_field: str | None,
    category: str | None,
    source_license: str | None,
    domain: str,
    n: int,
    seed: int = 0,
    offset: int = 0,
    known: set[str] | None = None,
    row_license_field: str | None = None,
    train_rows_only: bool = False,
    question_from: str | None = None,
    bundle_reader: Callable[[str], str | None] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream Hub rows mapped to ``question`` and ``gold`` seed fields.

    ``question_from='harbor_bundle'`` reads ``instruction.md`` from
    ``tasks_new/<task_id>.tar.gz`` when the index row has no question column.
    """
    if question_from not in (None, _HARBOR_BUNDLE):
        raise ValueError(
            f"unknown question_from {question_from!r}; expected {_HARBOR_BUNDLE!r}"
        )
    if question_from == _HARBOR_BUNDLE and bundle_reader is None:
        bundle_reader = build_harbor_bundle_reader(dataset, revision)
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
            required_fields = {"task_id"} if question_from == _HARBOR_BUNDLE else {question_field}
            if answer_field:
                required_fields.add(answer_field)
            if category_field:
                required_fields.add(category_field)
            missing_fields = required_fields - row.keys()
            if missing_fields:
                raise ValueError(
                    f"template dataset {dataset!r} rows lack fields "
                    f"{sorted(missing_fields)}; columns are {sorted(row.keys())}"
                )
            checked_fields = True
        if train_rows_only and _row_excluded_from_train(row):
            continue
        if str(row.get("pool") or "") in _VULN_REPRODUCTION_POOLS:
            continue
        if category is not None and row.get(category_field or "") != category:
            continue
        task_id = str(row.get("task_id") or "").strip()
        if question_from == _HARBOR_BUNDLE:
            question = strip_eq_markup(str(bundle_reader(task_id) or "").strip()) if bundle_reader else ""
        else:
            question = strip_eq_markup(str(row.get(question_field) or "").strip())
        answer = str(row.get(answer_field) or "").strip() if answer_field else ""
        if not question or (answer_field and not answer):
            continue
        license_label = source_license
        if row_license_field:
            row_license = str(row.get(row_license_field) or "").strip()
            if row_license:
                license_label = row_license
        require_publishable_license(dataset, license_label)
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
                "license": license_label,
            },
        }
        if task_id:
            raw["source"]["task_id"] = task_id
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


def _finish_attempt(
    attempt: Mapping[str, Any],
    *,
    base_side: Mapping[str, Any],
    sample: int,
    decontam: Mapping[str, Any] | None,
    token_budget: TrainingTokenBudget | None,
) -> dict[str, Any]:
    """The sidecar row for one gated attempt, after the domain and token-budget checks."""
    assistant = str(attempt["assistant"])
    check = dict(attempt["check"])
    question = str(base_side["question"])
    if base_side["domain"] == "cyber_controls" and check["ok"]:
        check = check_control_explanation(question, assistant, check)
    if decontam is not None:
        check["decontam"] = decontam
    if token_budget is not None:
        check["training_tokens"] = token_budget.check(question, assistant)
        if not check["training_tokens"]["ok"]:
            check = {**check, "ok": False, "detail": "training_token_budget"}
    teachers = attempt["teachers"]
    side = {
        **base_side,
        "kept": bool(check["ok"]),
        "hinted": attempt["hinted"],
        "sample": sample,
        "check": check,
        "teachers": teachers,
        "controller": attempt["controller"],
        "prompt_hash": attempt["prompt_hash"],
        "assistant": assistant,
    }
    if "teacher" in attempt:
        side["teacher"] = attempt["teacher"]
        side["teacher_sample"] = attempt["teacher_sample"]
    thinking = (teachers.get("reasoning") or {}).get("thinking")
    if thinking:
        side["thinking"] = thinking
    return side


def _tally(side: Mapping[str, Any], teacher_names: set[str], reject_reasons: Counter[str], *, gold: str) -> None:
    for t in side["teachers"].values():
        if isinstance(t, Mapping) and t.get("name"):
            teacher_names.add(str(t["name"]))
    check = side["check"]
    log_check(side["id"], side["sample"], check, gold=gold)
    if not check["ok"]:
        reject_reasons[str(check.get("detail") or "reject")] += 1


def _write_attempt(writer: RunWriter, side: Mapping[str, Any], *, wrote_train: bool) -> bool:
    """Write ``side``; the first kept attempt of a seed also goes to train. Returns wrote_train."""
    if side["kept"] and not wrote_train:
        train_row = {
            "id": side["id"],
            "messages": [
                {"role": "user", "content": side["question"]},
                {"role": "assistant", "content": side["assistant"]},
            ],
        }
        writer.write(train_row=train_row, sidecar=dict(side))
        return True
    writer.write(train_row=None, sidecar=dict(side))
    return wrote_train


def generate_template(
    *,
    domain: str,
    cfg: SynthConfig,
    roles: RoleClients,
    writer: RunWriter,
    source: Mapping[str, Any] | None = None,
    seeds: Iterable[dict[str, Any]] | None = None,
    known_paths: Sequence[Path] | None = None,
    factory: ClientFactory | None = None,
    corpus: EvalCorpus | None = None,
    token_budget: TrainingTokenBudget | None = None,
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
        hub_id = str((resolved_source or {}).get("dataset") or domain)
        require_publishable_license(
            hub_id, (resolved_source or {}).get("source_license")
        )
        stream = iter_hub_dataset(
            **resolved_source,
            domain=domain,
            n=cfg.limits.n,
            seed=cfg.limits.seed,
            offset=cfg.limits.offset,
            known=set() if cfg.limits.rerun_known else known,
        )
    teacher_names: set[str] = set()
    reject_reasons: Counter[str] = Counter()
    seed_i = 0
    sample_all = bool(cfg.limits.sample_all)
    for raw in stream:
        if raw.get("train_policy") == "never":
            raise ValueError("Evaluation records cannot be used as training seeds")
        seed = stamp_seed_meta(dict(raw), domain=domain, mode="template")
        question = strip_eq_markup(str(seed["question"]))
        gold = seed["gold"]
        seed["question"] = question
        rid = seed.get("id") or seed_id_from_question(question, prefix=domain[:4])
        seed["id"] = rid
        fp = user_fingerprint({"question": question})
        if fp in known and not cfg.limits.rerun_known:
            log(f"skip_known {rid}")
            continue
        row_source = seed.get("source") or {}
        meta = seed["meta"]
        seed_i += 1
        decontam = check_question_contamination(question, corpus) if corpus is not None else None
        rejection = str(decontam["detail"]) if decontam is not None and not decontam["ok"] else None
        if domain == "math" and incomplete_question(question):
            rejection = "incomplete_question"
        if rejection:
            reject_reasons[rejection] += 1
            writer.write(train_row=None, sidecar={
                "id": rid, "mode": "template", "domain": domain, "sample": 0,
                "kept": False, "question": question, "gold": gold, "assistant": "",
                "source": row_source, "check": {"ok": False, "detail": rejection, "decontam": decontam},
                **flatten_meta_for_sidecar(meta),
            })
            continue
        log(
            f"seed {seed_i}/{cfg.limits.n} {rid}: gold={gold!r} "
            f"topic={meta.get('topic')} difficulty={meta.get('difficulty')} "
            f"q={question[:80]!r}… samples≤{cfg.limits.samples} sample_all={sample_all}"
        )
        base_side = {
            "id": rid,
            "mode": "template",
            "domain": domain,
            "source": row_source,
            "question": question,
            "gold": gold,
            **flatten_meta_for_sidecar(meta),
        }
        wrote_train = False
        if cfg.limits.teacher_fanout:
            attempts = gate_template_fanout(
                roles, cfg=cfg, question=question, gold=gold, domain=domain, factory=factory
            )
            for sample_i, attempt in enumerate(attempts):
                side = _finish_attempt(
                    attempt, base_side=base_side, sample=sample_i, decontam=decontam, token_budget=token_budget
                )
                _tally(side, teacher_names, reject_reasons, gold=gold)
                wrote_train = _write_attempt(writer, side, wrote_train=wrote_train)
        else:
            for sample_i in range(max(1, cfg.limits.samples)):
                log(f"{rid} sample={sample_i}: calling teacher {roles.specs['reasoning'].name}")
                assistant, teachers, phash, check, hinted, controller = gate_template_row(
                    roles, cfg=cfg, question=question, gold=gold, domain=domain, factory=factory
                )
                attempt = {
                    "assistant": assistant,
                    "teachers": teachers,
                    "prompt_hash": phash,
                    "check": check,
                    "hinted": hinted,
                    "controller": controller,
                }
                side = _finish_attempt(
                    attempt, base_side=base_side, sample=sample_i, decontam=decontam, token_budget=token_budget
                )
                _tally(side, teacher_names, reject_reasons, gold=gold)
                had_train = wrote_train
                wrote_train = _write_attempt(writer, side, wrote_train=wrote_train)
                if wrote_train and not had_train and not sample_all:
                    break
        if wrote_train:
            known.add(fp)
        else:
            log(f"{rid}: all attempts rejected")
    if seeds is not None:
        source_note = f"injected seeds ({domain})"
    else:
        hub = (resolved_source or {}).get("dataset") or PHYSICS_HUB
        category = (resolved_source or {}).get("category") or domain
        license_note = (resolved_source or {}).get("source_license")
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
