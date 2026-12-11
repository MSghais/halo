"""Template-answer mode: stream a Hub Q/A source into seed rows."""

from __future__ import annotations

import hashlib
import json
import tarfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download, list_repo_files

from posttrain.datasets.prepare import require_publishable_license
from posttrain.synth.check import strip_eq_markup
from posttrain.synth.config import SynthConfig
from posttrain.synth.controller import gate_template_row
from posttrain.synth.decontam import EvalCorpus, check_question_contamination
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

# Harbor inventories keep held-out rows in the same Hub split as train.
_HELD_OUT_USAGE = frozenset({"quarantine_only", "held_out_eval"})
_HELD_OUT_POOLS = frozenset({"dev_panel_100"})
_NON_TRAIN_SPLITS = frozenset({"validation", "dev_100", "test", "eval", "evaluation", "valid"})
# Crash-reproduction tasks ask for a triggering input. Template seeds stay on repair text.
_VULN_REPRODUCTION_POOLS = frozenset({"vuln_reproduction_triage"})
_HARBOR_BUNDLE = "harbor_bundle"


def _record_excludes_train(record: Mapping[str, Any]) -> bool:
    if record.get("training_admissible") is False:
        return True
    if str(record.get("usage") or "") in _HELD_OUT_USAGE:
        return True
    if str(record.get("pool") or "") in _HELD_OUT_POOLS:
        return True
    inner = str(record.get("split") or "").strip()
    return bool(inner) and inner in _NON_TRAIN_SPLITS


def _row_excluded_from_train(row: Mapping[str, Any]) -> bool:
    """True for quarantine, held-out, or non-train rows inside a Harbor inventory split."""
    if str(row.get("usage") or "") in _HELD_OUT_USAGE:
        return True
    if str(row.get("pool") or "") in _HELD_OUT_POOLS:
        return True
    if row.get("training_admissible") is False:
        return True
    column_split = str(row.get("split") or "").strip()
    if column_split in _NON_TRAIN_SPLITS:
        return True
    raw_json = row.get("source_record_json")
    if not isinstance(raw_json, str) or not raw_json.strip():
        return False
    try:
        record = json.loads(raw_json)
    except json.JSONDecodeError:
        return False
    return isinstance(record, dict) and _record_excludes_train(record)


def read_harbor_instruction(archive: tarfile.TarFile) -> str | None:
    """Text of ``instruction.md`` in a Harbor archive.

    Symlinks are ignored so a link named ``instruction.md`` cannot stand in for
    ``solution/``.
    """
    members = [
        member
        for member in archive.getmembers()
        if member.isfile()
        and not member.issym()
        and not member.islnk()
        and PurePosixPath(member.name).name == "instruction.md"
    ]
    if not members:
        return None
    member = min(members, key=lambda item: len(item.name))
    handle = archive.extractfile(member)
    if handle is None:
        return None
    return handle.read().decode("utf-8", "replace").strip()


def build_harbor_bundle_reader(
    dataset: str, revision: str | None
) -> Callable[[str], str | None]:
    """Read ``tasks_new/<task_id>.tar.gz`` from a dataset repo. Missing ids return None."""
    names: set[str] | None = None

    def read(task_id: str) -> str | None:
        nonlocal names
        if names is None:
            files = list_repo_files(dataset, repo_type="dataset", revision=revision)
            names = {
                Path(path).name.removesuffix(".tar.gz")
                for path in files
                if path.startswith("tasks_new/") and path.endswith(".tar.gz")
            }
            log(f"harbor bundles: {len(names)} archives in tasks_new; other index rows are skipped")
        if task_id not in names:
            return None
        path = hf_hub_download(
            dataset,
            f"tasks_new/{task_id}.tar.gz",
            repo_type="dataset",
            revision=revision,
        )
        with tarfile.open(path) as archive:
            text = read_harbor_instruction(archive)
        if not text:
            log(f"harbor {task_id}: archive has no instruction.md")
        return text

    return read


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
            known=known,
        )
    teacher_names: set[str] = set()
    reject_reasons: Counter[str] = Counter()
    seed_i = 0
    sample_all = bool(cfg.limits.sample_all)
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
        decontam = check_question_contamination(question, corpus) if corpus is not None else None
        if decontam is not None and not decontam["ok"]:
            reject_reasons[str(decontam["detail"])] += 1
            writer.write(train_row=None, sidecar={
                "id": rid, "mode": "template", "domain": domain, "sample": 0,
                "kept": False, "question": question, "gold": gold, "assistant": "",
                "source": row_source, "check": {"ok": False, "decontam": decontam},
                **flatten_meta_for_sidecar(meta),
            })
            continue
        log(
            f"seed {seed_i}/{cfg.limits.n} {rid}: gold={gold!r} "
            f"topic={meta.get('topic')} difficulty={meta.get('difficulty')} "
            f"q={question[:80]!r}… samples≤{cfg.limits.samples} sample_all={sample_all}"
        )
        wrote_train = False
        for sample_i in range(max(1, cfg.limits.samples)):
            log(f"{rid} sample={sample_i}: calling teacher {roles.specs['reasoning'].name}")
            assistant, teachers, phash, check, hinted, controller = gate_template_row(
                roles, cfg=cfg, question=question, gold=gold, factory=factory
            )
            if decontam is not None:
                check["decontam"] = decontam
            if token_budget is not None:
                check["training_tokens"] = token_budget.check(question, assistant)
                if not check["training_tokens"]["ok"]:
                    check = {**check, "ok": False, "detail": "training_token_budget"}
            for t in teachers.values():
                if isinstance(t, Mapping) and t.get("name"):
                    teacher_names.add(str(t["name"]))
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
                "controller": controller,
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
