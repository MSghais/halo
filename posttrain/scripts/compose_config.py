#!/usr/bin/env python3
"""Compose Halo YAMLs from catalog domains + student/teacher registry.

Usage (repo root; --track defaults to $POSTTRAIN_TRACK, else the only track):

    python posttrain/scripts/compose_config.py list domains
    python posttrain/scripts/compose_config.py --track mistral list students
    python posttrain/scripts/compose_config.py show domain math
    python posttrain/scripts/compose_config.py compose \\
      --method sft --domain math --student ministral3-3b-base
    python posttrain/scripts/compose_config.py compose \\
      --method teacher-distill --domain general --student ministral3-3b-base \\
      --teacher ministral3-8b-base
    python posttrain/scripts/compose_config.py compose \\
      --method teacher-distill --domain math --student ministral3-3b-base \\
      --teacher ministral3-8b-base --data synth
    python posttrain/scripts/compose_config.py compose \\
      --method dpo --domain math --student ministral3-8b-instruct
    python posttrain/scripts/compose_config.py compose \\
      --method grpo/offline --domain math --student ministral3-8b-instruct
    python posttrain/scripts/compose_config.py matrix \\
      --method sft

Reads the track's models.yaml and configs/templates/, writes its configs/generated/.
Does not launch Modal. Domains with halo_ready: false need a prepare sidecar
(``datasets/prepare.py``) listing Hub messages datasets. Distill refuses
tokenizer_family mismatch. ``--data synth`` for sft / teacher-distill reads
``datasets/out/synth/<domain>/train.jsonl``. ``--traces-mix domain`` adds the converted
agent traces the domain lists under ``trace_sources``; ``--data traces`` trains on them alone. DPO and offline GRPO always read
``datasets/out/synth/<domain>/{dpo,grpo_offline}.jsonl``
(built by ``python -m posttrain.synth.export --domain <domain>``).
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    print("PyYAML required: pip install pyyaml", file=sys.stderr)
    raise SystemExit(2) from None

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from posttrain.layout import (  # noqa: E402
    DATASETS_DIR,
    REPO_ROOT,
    Track,
    checkout_relative,
    load_track,
)

if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

from catalog_lib import (  # noqa: E402
    as_list,
    domain_eval_benchmarks,
    load_catalog,
    load_ready_sidecar,
    resolve_domain_halo_dataset,
    resolve_domain_trace_dataset,
    resolve_prepared_halo_dataset,
)

METHODS = ("sft", "teacher-distill", "dpo", "kto", "grpo/offline")
ADAPTERS = ("lora", "qlora", "full")
FULL_FT_LEARNING_RATE = 1.0e-5
# TRL KTO guidance: keep desirable_weight·n_true / (undesirable_weight·n_false) in [1, 4/3].
KTO_WEIGHT_RATIO_MIN = 1.0
KTO_WEIGHT_RATIO_MAX = 4.0 / 3.0
_QUANT_KEYS = ("load_in_4bit", "load_in_8bit", "use_bnb_nested_quant")
_LORA_KEYS = (
    "use_peft",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "lora_target_modules",
    "lora_modules_to_save",
    "use_dora",
    "use_rslora",
)

TEMPLATE_NAMES = {
    "sft": "sft_base.yaml",
    "teacher-distill": "distill_base.yaml",
    "dpo": "dpo_base.yaml",
    "kto": "kto_base.yaml",
    "grpo/offline": "grpo_offline_base.yaml",
}

# Preference / offline methods that train on synth exports, not catalog chat mixes.
SYNTH_EXPORT_METHODS = {
    "dpo": "dpo",
    "kto": "kto",
    "grpo/offline": "grpo_offline",
}

# Chat methods that may take --data synth / traces and the synth / traces mixes.
MESSAGE_SYNTH_METHODS = frozenset({"sft", "teacher-distill"})
# Halo's parser accepts assistant_message_template only on conversation-render
# configs. DPO, KTO and offline GRPO reject the key as unused.
CONVERSATION_RENDER_METHODS = frozenset({"sft", "teacher-distill"})
# Recipe-backed students (Qwen4) train SFT from the recipe file. Stage-two methods
# start from the track template and keep these model settings from that recipe.
_RECIPE_STAGE2_METHODS = frozenset({"kto", "grpo/offline"})
_RECIPE_MODEL_KEYS = (
    "text_only_model",
    "tokenizer_subfolder",
    "attn_implementation",
    "moe_balancing",
    "lora_r",
    "lora_alpha",
    "lora_target_modules",
)
# catalog: the domain mix; synth: its synth train.jsonl; traces: its converted trace_sources.
DATA_SOURCES = ("catalog", "synth", "traces")
# Add the domain's synth train.jsonl to the catalog mix: ``train`` keeps synth rows out of the
# held-out split (Modal folds them into train), ``train-eval`` splits them like every source.
SYNTH_MIXES = ("none", "train", "train-eval")
# Add the converted agent traces a domain lists under ``trace_sources`` to its catalog mix.
TRACE_MIXES = ("none", "domain")


def load_models(track: Track) -> dict:
    return yaml.safe_load(track.models_path.read_text(encoding="utf-8"))


def _method_slug(method: str) -> str:
    return method.replace("/", "-")


def stem_for(
    student_id: str,
    domain: str,
    method: str,
    teacher_id: str | None = None,
    adapter: str = "lora",
    synth_mix: str = "none",
    traces_mix: str = "none",
) -> str:
    parts = [student_id, domain, _method_slug(method)]
    if teacher_id:
        parts.append(teacher_id)
    parts.append(adapter)
    if synth_mix != "none":
        parts.append(f"synth-{synth_mix}")
    if traces_mix != "none":
        parts.append("traces")
    return "__".join(parts)


def apply_adapter(cfg: dict, *, method: str, adapter: str) -> None:
    """Mutate a composed recipe for ``lora``, ``qlora``, or ``full``."""
    if adapter not in ADAPTERS:
        raise ValueError(f"unsupported adapter: {adapter!r}; expected {ADAPTERS}")
    for key in _QUANT_KEYS:
        cfg.pop(key, None)
    if adapter == "full":
        for key in _LORA_KEYS:
            cfg.pop(key, None)
        cfg["use_peft"] = False
        if method in ("sft", "teacher-distill"):
            cfg["learning_rate"] = FULL_FT_LEARNING_RATE
        return
    cfg["use_peft"] = True
    if adapter == "qlora":
        cfg["load_in_4bit"] = True
        cfg["use_bnb_nested_quant"] = True


def load_template(method: str, track: Track) -> dict:
    name = TEMPLATE_NAMES.get(method)
    if name is None:
        raise ValueError(f"no template mapped for method {method!r}; expected {METHODS}")
    path = track.configs_dir / "templates" / name
    if not path.is_file():
        raise FileNotFoundError(f"missing template: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"template must be a mapping: {path}")
    return data


def kto_label_weights(n_true: int, n_false: int) -> tuple[float, float]:
    """Return ``(desirable_weight, undesirable_weight)`` so the label ratio lands in [1, 4/3]."""
    if n_true < 1 or n_false < 1:
        raise ValueError(
            f"KTO needs both labels (true={n_true}, false={n_false}); "
            "rebuild the export or pick another domain"
        )
    desirable = 1.0
    undesirable = n_true / n_false
    ratio = desirable * n_true / (undesirable * n_false)
    if not (KTO_WEIGHT_RATIO_MIN <= ratio <= KTO_WEIGHT_RATIO_MAX):
        raise ValueError(
            f"KTO weight ratio {ratio} outside [{KTO_WEIGHT_RATIO_MIN}, {KTO_WEIGHT_RATIO_MAX}] "
            f"for true={n_true} false={n_false}"
        )
    return desirable, undesirable


def resolve_synth_export(domain_id: str, export_name: str) -> str:
    """Return the checkout-relative path of a non-empty synth method export.

    For ``grpo_offline``, every kept row must have at least two completions
    (size-1 groups have no GRPO signal). For ``kto``, both labels must appear.
    """
    path = DATASETS_DIR / "out" / "synth" / domain_id / f"{export_name}.jsonl"
    if not path.is_file():
        raise ValueError(
            f"missing synth export for domain {domain_id!r}: {path}; "
            f"run: python -m posttrain.synth.export --domain {domain_id}"
        )
    n_rows = 0
    n_true = 0
    n_false = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            n_rows += 1
            if export_name == "grpo_offline":
                row = json.loads(text)
                completions = row.get("completions") or []
                rewards = row.get("rewards") or []
                if len(completions) < 2:
                    raise ValueError(
                        f"grpo_offline row {row.get('id')!r} has "
                        f"{len(completions)} completion(s); need ≥2. "
                        f"Rebuild: python -m posttrain.synth.export --domain {domain_id}"
                    )
                if len(rewards) != len(completions):
                    raise ValueError(
                        f"grpo_offline row {row.get('id')!r}: "
                        f"len(rewards)={len(rewards)} != len(completions)={len(completions)}"
                    )
            elif export_name == "kto":
                row = json.loads(text)
                label = row.get("label")
                if label is True:
                    n_true += 1
                elif label is False:
                    n_false += 1
                else:
                    raise ValueError(
                        f"kto row {row.get('id')!r} needs a bool label; got {label!r}"
                    )
    if n_rows == 0:
        raise ValueError(
            f"empty synth export for domain {domain_id!r}: {path}; "
            f"run: python -m posttrain.synth.export --domain {domain_id}"
        )
    if export_name == "kto" and (n_true < 1 or n_false < 1):
        raise ValueError(
            f"kto export for domain {domain_id!r} has a single label "
            f"(true={n_true}, false={n_false}); need both. "
            f"Rebuild: python -m posttrain.synth.export --domain {domain_id}"
        )
    return checkout_relative(path)


def count_kto_labels(path: Path) -> tuple[int, int]:
    """Return ``(n_true, n_false)`` for a KTO JSONL file."""
    n_true = 0
    n_false = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            label = json.loads(text).get("label")
            if label is True:
                n_true += 1
            elif label is False:
                n_false += 1
            else:
                raise ValueError(f"kto row needs a bool label; got {label!r}")
    return n_true, n_false


def resolve_checkout_path(raw: str | None, track: Track) -> str | None:
    """Map a template/data path to a repo-root-relative path.

    Accepts null, absolute paths inside the checkout, `posttrain/...` values, or paths
    relative to the track's configs/ (e.g. templates/foo.jinja).
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith("posttrain/"):
        return text
    candidate = Path(text)
    if candidate.is_absolute():
        try:
            return checkout_relative(candidate)
        except ValueError as e:
            raise ValueError(f"path outside the checkout: {text}") from e
    return checkout_relative(track.configs_dir / candidate)


def rewrite_dataset_paths(dataset: list | str, track: Track) -> list | str:
    """Rewrite local JSONL paths to checkout-relative paths; leave Hub ids."""

    def _one(item: str) -> str:
        text = str(item)
        if not (text.endswith(".jsonl") or text.startswith("posttrain/")):
            return text
        resolved = resolve_checkout_path(text, track)
        return resolved if resolved is not None else text

    if isinstance(dataset, list):
        return [_one(x) for x in dataset]
    return _one(dataset)


def _require_student(models: dict, student_id: str) -> dict:
    students = models.get("students") or {}
    if student_id not in students:
        known = ", ".join(sorted(students)) or "(none)"
        raise ValueError(f"unknown student: {student_id}; known: {known}")
    return dict(students[student_id])


def _require_teacher(models: dict, teacher_id: str) -> dict:
    teachers = models.get("teachers") or {}
    if teacher_id not in teachers:
        known = ", ".join(sorted(teachers)) or "(none)"
        raise ValueError(f"unknown teacher: {teacher_id}; known: {known}")
    return dict(teachers[teacher_id])


def _require_domain(catalog: dict, domain_id: str) -> dict:
    domains = catalog.get("domains") or {}
    if domain_id not in domains:
        known = ", ".join(sorted(domains)) or "(none)"
        raise ValueError(f"unknown domain: {domain_id}; known: {known}")
    return dict(domains[domain_id])


def apply_train_batch(cfg: dict, student: dict, method: str) -> None:
    """Set ``method``'s one-GPU train batch from the student's ``train_batch`` entry in models.yaml.

    Raises ValueError on a key other than the two batch fields or a value that is not a
    positive integer.
    """
    batch = (student.get("train_batch") or {}).get(method)
    if batch is None:
        return
    allowed = {"per_device_train_batch_size", "gradient_accumulation_steps"}
    if not isinstance(batch, dict) or not batch or set(batch) - allowed:
        raise ValueError(f"train_batch.{method} takes only {sorted(allowed)}, got {batch!r}")
    for key, value in batch.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"train_batch.{method}.{key} must be a positive integer, got {value!r}")
    cfg.update(batch)


def spread_over_gpus(cfg: dict, gpus: int) -> None:
    """Fit a one-GPU recipe to ``gpus`` GPUs at the same effective batch.

    Divides ``gradient_accumulation_steps`` by ``gpus``, else ``per_device_train_batch_size``
    when only it divides, and, on a recipe that sets ``expert_parallel_size``, spreads the
    experts over all of them. Raises ValueError when ``gpus`` divides neither.
    """
    if gpus < 1:
        raise ValueError(f"--gpus must be a positive integer, got {gpus}")
    if gpus == 1:
        return
    accumulation = cfg.get("gradient_accumulation_steps", 1)
    batch = cfg.get("per_device_train_batch_size", 1)
    if accumulation % gpus == 0:
        cfg["gradient_accumulation_steps"] = accumulation // gpus
    elif batch % gpus == 0:
        cfg["per_device_train_batch_size"] = batch // gpus
    else:
        raise ValueError(
            f"--gpus {gpus} divides neither gradient_accumulation_steps={accumulation} nor "
            f"per_device_train_batch_size={batch}; pick a GPU count that keeps the effective batch whole"
        )
    if "expert_parallel_size" in cfg:
        cfg["expert_parallel_size"] = gpus


def compose_payload(
    *,
    method: str,
    domain_id: str,
    student_id: str,
    teacher_id: str | None,
    catalog: dict,
    track: Track,
    data: str = "catalog",
    adapter: str = "lora",
    synth_mix: str = "none",
    traces_mix: str = "none",
    gpus: int = 1,
) -> tuple[dict, dict, str]:
    if method not in METHODS:
        raise ValueError(f"unsupported method: {method}; expected {METHODS}")
    if data not in DATA_SOURCES:
        raise ValueError(f"unsupported data source: {data!r}; expected {DATA_SOURCES}")
    if adapter not in ADAPTERS:
        raise ValueError(f"unsupported adapter: {adapter!r}; expected {ADAPTERS}")
    if synth_mix not in SYNTH_MIXES:
        raise ValueError(f"unsupported synth mix: {synth_mix!r}; expected {SYNTH_MIXES}")
    if data == "traces" and method not in MESSAGE_SYNTH_METHODS:
        raise ValueError(f"--data traces is not supported for method {method!r}")
    if synth_mix != "none" and (data != "catalog" or method not in MESSAGE_SYNTH_METHODS):
        raise ValueError(
            f"--synth-mix {synth_mix} adds synth rows to a catalog mix; "
            f"it needs --data catalog and one of {sorted(MESSAGE_SYNTH_METHODS)}"
        )
    if traces_mix not in TRACE_MIXES:
        raise ValueError(f"unsupported traces mix: {traces_mix!r}; expected {TRACE_MIXES}")
    if traces_mix != "none" and (data != "catalog" or method not in MESSAGE_SYNTH_METHODS):
        raise ValueError(
            f"--traces-mix {traces_mix} adds agent traces to a catalog mix; "
            f"it needs --data catalog and one of {sorted(MESSAGE_SYNTH_METHODS)}"
        )

    dom = _require_domain(catalog, domain_id)
    export_name = SYNTH_EXPORT_METHODS.get(method)
    if export_name is not None:
        # catalog and synth both name the method export. Stacks pass data: synth.
        halo_dataset = resolve_synth_export(domain_id, export_name)
    elif data == "synth":
        if method not in MESSAGE_SYNTH_METHODS:
            raise ValueError(f"--data synth is not supported for method {method!r}")
        halo_dataset = resolve_synth_export(domain_id, "train")
    elif data == "traces":
        halo_dataset = resolve_domain_trace_dataset(catalog, domain_id)
    elif dom.get("halo_ready"):
        halo_dataset = resolve_domain_halo_dataset(catalog, domain_id)
    else:
        halo_dataset = resolve_prepared_halo_dataset(domain_id)
        if not halo_dataset:
            raise ValueError(
                f"domain {domain_id!r} is not halo_ready; "
                f"run: uv run --group local python datasets/prepare.py --domain {domain_id}"
            )
        side = load_ready_sidecar(domain_id) or {}
        needed = {
            src.get("ref")
            for src in dom.get("train_sources") or []
            if src.get("ref") and not src.get("include_in_halo", True)
        }
        prepared = {row.get("entry_id") for row in side.get("sources") or []}
        missing = sorted(needed - prepared)
        if missing:
            raise ValueError(
                f"domain {domain_id!r} prepare sidecar missing sources {missing}; "
                f"run: uv run --group local python datasets/prepare.py --domain {domain_id}"
            )
    if not halo_dataset:
        raise ValueError(f"domain {domain_id!r} has empty resolved halo_dataset")
    synth_dataset = None
    if synth_mix != "none":
        synth_dataset = resolve_synth_export(domain_id, "train")
        halo_dataset = [*as_list(halo_dataset), synth_dataset]
    trace_dataset: list[str] = []
    if traces_mix == "domain":
        trace_dataset = resolve_domain_trace_dataset(catalog, domain_id)
        halo_dataset = [*as_list(halo_dataset), *trace_dataset]

    models = load_models(track)
    student = _require_student(models, student_id)
    teacher = None
    if method == "teacher-distill":
        if not teacher_id:
            raise ValueError("--teacher is required for method teacher-distill")
        teacher = _require_teacher(models, teacher_id)
        sf = student.get("tokenizer_family")
        tf = teacher.get("tokenizer_family")
        if sf != tf:
            raise ValueError(
                f"tokenizer_family mismatch: student {student_id}={sf!r} "
                f"vs teacher {teacher_id}={tf!r}"
            )
    elif teacher_id:
        raise ValueError("--teacher is only valid with --method teacher-distill")

    stem = stem_for(student_id, domain_id, method, teacher_id, adapter, synth_mix, traces_mix)
    if recipe_path := student.get("sft_lora_recipe"):
        recipe = yaml.safe_load((REPO_ROOT / recipe_path).read_text(encoding="utf-8"))
        if recipe["model_name_or_path"] != student["model_name_or_path"]:
            raise ValueError(f"{recipe_path} does not match {student_id}")
        if (method, adapter) == ("sft", "lora"):
            cfg = recipe
            # Keep the workshop schedule and one conversation per row for small samples.
            cfg.update(
                packing=False,
                max_length=2048,
                per_device_eval_batch_size=4,
                gradient_accumulation_steps=4,
                warmup_steps=2,
                # Evaluate before each save, so the last checkpoint's trainer_state carries the
                # trained held-out loss (an epoch-end eval runs after it).
                eval_strategy="steps",
                eval_steps=0.25,
                eval_on_start=True,
            )
        elif method in _RECIPE_STAGE2_METHODS and adapter == "lora":
            try:
                cfg = load_template(method, track)
            except FileNotFoundError as exc:
                raise ValueError(
                    f"track {track.name!r} has no template for method {method!r}: {exc}"
                ) from exc
            for key in _RECIPE_MODEL_KEYS:
                if key in recipe:
                    cfg[key] = recipe[key]
        else:
            raise ValueError(
                f"{student_id} supports only --method sft --adapter lora, "
                "or kto / grpo/offline with --adapter lora"
            )
    else:
        try:
            cfg = load_template(method, track)
        except FileNotFoundError as exc:
            raise ValueError(
                f"track {track.name!r} has no template for method {method!r}: {exc}"
            ) from exc
    # Per-student fields for one GPU (models.yaml modal.gpu), e.g. a smaller EP.
    cfg.update(student.get("config_overrides") or {})
    apply_train_batch(cfg, student, method)
    spread_over_gpus(cfg, gpus)
    apply_adapter(cfg, method=method, adapter=adapter)
    cfg["model_name_or_path"] = student["model_name_or_path"]
    cfg["dataset"] = rewrite_dataset_paths(halo_dataset, track)
    if method not in SYNTH_EXPORT_METHODS:
        cfg["conversation_field"] = cfg.get("conversation_field") or "messages"
    else:
        cfg.pop("conversation_field", None)
    kto_counts = None
    if method == "kto":
        kto_path = DATASETS_DIR / "out" / "synth" / domain_id / "kto.jsonl"
        n_true, n_false = count_kto_labels(kto_path)
        desirable, undesirable = kto_label_weights(n_true, n_false)
        cfg["desirable_weight"] = desirable
        cfg["undesirable_weight"] = undesirable
        kto_counts = {"n_true": n_true, "n_false": n_false}
    cfg["output_dir"] = f"checkpoints/{stem}"
    cfg["run_name"] = stem
    cfg["report_to"] = "none"

    chat_template = student.get("chat_template")
    if chat_template:
        cfg["chat_template"] = resolve_checkout_path(chat_template, track)
    else:
        cfg.pop("chat_template", None)
    if method in CONVERSATION_RENDER_METHODS:
        assistant = student.get("assistant_message_template")
        if assistant:
            cfg["assistant_message_template"] = assistant
    else:
        cfg.pop("assistant_message_template", None)

    if teacher is not None:
        cfg["teacher_model"] = teacher["model_name_or_path"]
    if synth_mix == "train" and not 0 < (cfg.get("test_size") or 0) < 1:
        raise ValueError("--synth-mix train needs 0 < test_size < 1 in the recipe for the catalog held-out split")

    evals = domain_eval_benchmarks(catalog, domain_id)
    meta = {
        "track": track.name,
        "student_id": student_id,
        "teacher_id": teacher_id,
        "domain": domain_id,
        "method": method,
        "adapter": adapter,
        "data": data,
        "synth_mix": synth_mix,
        "synth_dataset": rewrite_dataset_paths(synth_dataset, track) if synth_dataset else None,
        "traces_mix": traces_mix,
        "trace_dataset": rewrite_dataset_paths(trace_dataset, track),
        "halo_dataset": cfg["dataset"],
        "eval_benchmarks": evals,
        "tokenizer_family": student.get("tokenizer_family"),
        "model_name_or_path": student["model_name_or_path"],
        "teacher_model": (teacher or {}).get("model_name_or_path"),
        "stem": stem,
        "gpus": gpus,
        "claim": False,
        "checkout_root": str(REPO_ROOT),
        "note": (
            "Generated by compose_config.py. Paths are relative to the Halo "
            "checkout root. Never put eval_benchmarks into dataset: "
            "(train_policy: never). report_to is none."
        ),
    }
    if kto_counts is not None:
        meta["kto_labels"] = kto_counts
    return cfg, meta, stem


def _header_comment(meta: dict) -> str:
    primary = [
        e.get("ref")
        for e in (meta.get("eval_benchmarks") or [])
        if e.get("role") == "primary"
    ]
    lines = [
        "# Generated by compose_config.py — not a claim.",
        f"# student={meta['student_id']} domain={meta['domain']} "
        f"method={meta['method']} adapter={meta.get('adapter', 'lora')}",
    ]
    if meta.get("teacher_id"):
        lines.append(f"# teacher={meta['teacher_id']}")
    lines.append(f"# primary_eval={','.join(primary) or '(none)'}")
    lines.append(
        "# WARNING: never put catalog eval_benchmarks into dataset: "
        "(train_policy: never)."
    )
    lines.append("")
    return "\n".join(lines)


def write_composed(cfg: dict, meta: dict, stem: str, track: Track) -> tuple[Path, Path]:
    generated = track.configs_dir / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    yaml_path = generated / f"{stem}.yaml"
    meta_path = generated / f"{stem}.meta.json"
    body = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
    yaml_path.write_text(_header_comment(meta) + body, encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return yaml_path, meta_path


def _rel_config(path: Path, track: Track) -> str:
    return path.relative_to(track.configs_dir).as_posix()


def _print_next(method: str, rel: str, track: Track, gpus: int = 1) -> None:
    checkout_cfg = checkout_relative(track.configs_dir / rel)
    dry = (
        f"python posttrain/scripts/launch_halo.py --track {track.name} "
        f"--method {method} --config {rel} --dry-run"
    )
    halo = (
        f"halo launch {method} {checkout_cfg} -n {gpus} -- "
        "--max_steps=10 --report_to=none"
    )
    modal = (
        f"POSTTRAIN_TRACK={track.name} HALO_HF_PUSH=0 "
        "modal run posttrain/modal/halo_app.py::dry_run "
        f"--method {method} --config {rel}"
    )
    print(f"# next: {dry}")
    print(f"# checkout: {halo}")
    print(f"# modal: {modal}")


def cmd_list(args: argparse.Namespace) -> int:
    what = args.what
    catalog = load_catalog()
    models = load_models(load_track(args.track))

    if what == "domains":
        domains = catalog.get("domains") or {}
        print(f"{'domain':12} {'ready':5} {'#train':6} {'#eval':5} sector")
        print("-" * 56)
        for name, dom in sorted(domains.items()):
            n_train = len(dom.get("train_sources") or [])
            n_eval = len(dom.get("eval_benchmarks") or [])
            if dom.get("halo_ready"):
                ready = "true"
            elif load_ready_sidecar(name):
                ready = "prep"
            else:
                ready = "false"
            print(
                f"{name:12} {ready:5} "
                f"{n_train:<6} {n_eval:<5} {dom.get('sector') or ''}"
            )
        return 0

    if what == "students":
        students = models.get("students") or {}
        print(f"{'id':22} {'role':10} {'tokenizer_family':24} model")
        print("-" * 88)
        for sid, row in sorted(students.items()):
            print(
                f"{sid:22} {str(row.get('role') or ''):10} "
                f"{str(row.get('tokenizer_family') or ''):24} "
                f"{row.get('model_name_or_path')}"
            )
        return 0

    if what == "teachers":
        teachers = models.get("teachers") or {}
        print(f"{'id':22} {'tokenizer_family':24} model")
        print("-" * 72)
        for tid, row in sorted(teachers.items()):
            print(
                f"{tid:22} {str(row.get('tokenizer_family') or ''):24} "
                f"{row.get('model_name_or_path')}"
            )
        return 0

    print(f"unknown list target: {what}", file=sys.stderr)
    return 2


def cmd_show(args: argparse.Namespace) -> int:
    if args.kind != "domain":
        print(f"unknown show kind: {args.kind}", file=sys.stderr)
        return 2
    catalog = load_catalog()
    domain_id = args.name
    try:
        dom = _require_domain(catalog, domain_id)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    prepared = resolve_prepared_halo_dataset(domain_id)
    resolved = (
        resolve_domain_halo_dataset(catalog, domain_id)
        if dom.get("halo_ready")
        else prepared
    )
    payload = {
        "id": domain_id,
        "sector": dom.get("sector"),
        "halo_ready": dom.get("halo_ready"),
        "prepared": bool(prepared),
        "train_sources": dom.get("train_sources") or [],
        "trace_sources": dom.get("trace_sources") or [],
        "eval_benchmarks": domain_eval_benchmarks(catalog, domain_id),
        "resolved_halo_dataset": resolved,
        "notes": dom.get("notes"),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def cmd_compose(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    track = load_track(args.track)
    try:
        cfg, meta, stem = compose_payload(
            method=args.method,
            domain_id=args.domain,
            student_id=args.student,
            teacher_id=args.teacher,
            catalog=catalog,
            track=track,
            data=args.data,
            adapter=args.adapter,
            synth_mix=args.synth_mix,
            traces_mix=args.traces_mix,
            gpus=args.gpus,
        )
    except (ValueError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
        return 2

    yaml_path, meta_path = write_composed(cfg, meta, stem, track)
    rel = _rel_config(yaml_path, track)
    print(f"wrote {yaml_path}")
    print(f"wrote {meta_path}")
    print(f"config={rel}")
    _print_next(args.method, rel, track, args.gpus)
    return 0


def cmd_matrix(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    track = load_track(args.track)
    models = load_models(track)
    method = args.method
    data = args.data
    adapter = args.adapter
    domains = {
        name: dom
        for name, dom in (catalog.get("domains") or {}).items()
        if dom.get("halo_ready")
    }
    students = models.get("students") or {}
    teachers = models.get("teachers") or {}

    cells: list[tuple[str, str, str | None]] = []
    for domain_id in sorted(domains):
        for student_id, student in sorted(students.items()):
            if method == "sft" or method in SYNTH_EXPORT_METHODS:
                cells.append((domain_id, student_id, None))
                continue
            sf = student.get("tokenizer_family")
            for teacher_id, teacher in sorted(teachers.items()):
                if teacher.get("tokenizer_family") != sf:
                    continue
                cells.append((domain_id, student_id, teacher_id))

    if not cells:
        print("no matrix cells (no halo_ready domains or no compatible pairs)", file=sys.stderr)
        return 2

    print(
        f"# matrix method={method} adapter={adapter} data={data} "
        f"cells={len(cells)} (write YAML + argv; no Modal)\n"
    )
    for domain_id, student_id, teacher_id in cells:
        try:
            cfg, meta, stem = compose_payload(
                method=method,
                domain_id=domain_id,
                student_id=student_id,
                teacher_id=teacher_id,
                catalog=catalog,
                track=track,
                data=data,
                adapter=adapter,
            )
        except (ValueError, FileNotFoundError) as e:
            print(f"# skip {student_id}/{domain_id}/{teacher_id}: {e}", file=sys.stderr)
            continue
        yaml_path, _meta_path = write_composed(cfg, meta, stem, track)
        rel = _rel_config(yaml_path, track)
        argv = [
            "python",
            "posttrain/scripts/launch_halo.py",
            "--track",
            track.name,
            "--method",
            method,
            "--config",
            rel,
            "--dry-run",
        ]
        print(f"# {stem}")
        print(" ".join(shlex.quote(a) for a in argv))
        print()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", default=None, help="track under posttrain/tracks/")
    sub = p.add_subparsers(dest="cmd", required=True)

    list_p = sub.add_parser("list", help="list domains / students / teachers")
    list_p.add_argument(
        "what",
        choices=("domains", "students", "teachers"),
        help="what to list",
    )

    show_p = sub.add_parser("show", help="show one domain mix (JSON)")
    show_p.add_argument("kind", choices=("domain",))
    show_p.add_argument("name", help="domain id")

    compose_p = sub.add_parser("compose", help="write one generated Halo YAML")
    compose_p.add_argument("--method", required=True, choices=METHODS)
    compose_p.add_argument("--domain", required=True)
    compose_p.add_argument("--student", required=True)
    compose_p.add_argument("--teacher", default=None)
    compose_p.add_argument(
        "--adapter",
        default="lora",
        choices=ADAPTERS,
        help="lora (default), qlora, or full fine-tune",
    )
    compose_p.add_argument(
        "--data",
        default="catalog",
        choices=DATA_SOURCES,
        help="catalog mix (default), synth train.jsonl or the domain's trace_sources alone (traces), "
        "for sft / teacher-distill",
    )
    compose_p.add_argument(
        "--synth-mix",
        default="none",
        choices=SYNTH_MIXES,
        help="add synth train.jsonl to the catalog mix: train (training split only) or train-eval (both splits)",
    )
    compose_p.add_argument(
        "--traces-mix",
        default="none",
        choices=TRACE_MIXES,
        help="domain: add the converted agent traces the domain lists under trace_sources",
    )
    compose_p.add_argument(
        "--gpus",
        type=int,
        default=1,
        help="GPUs to train on (default 1): divides gradient_accumulation_steps by it and, "
        "on an MoE recipe, sets expert_parallel_size to it",
    )

    matrix_p = sub.add_parser(
        "matrix",
        help="write halo_ready × student [× teacher] YAMLs and print dry-run argv",
    )
    matrix_p.add_argument("--method", required=True, choices=METHODS)
    matrix_p.add_argument(
        "--adapter",
        default="lora",
        choices=ADAPTERS,
        help="lora (default), qlora, or full fine-tune",
    )
    matrix_p.add_argument(
        "--data",
        default="catalog",
        choices=DATA_SOURCES,
        help="catalog mix (default), synth train.jsonl or the domain's trace_sources alone (traces), "
        "for sft / teacher-distill",
    )

    args = p.parse_args(argv)
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "show":
        return cmd_show(args)
    if args.cmd == "compose":
        return cmd_compose(args)
    if args.cmd == "matrix":
        return cmd_matrix(args)
    print(f"unknown command: {args.cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
