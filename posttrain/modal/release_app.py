"""Evaluate a Halo run and publish it to the Hugging Face Hub (Modal).

Separate app from halo_app.py so the training launcher stays unchanged. Uses the same
Halo image (same torch / transformers that trained the checkpoint) plus lm-eval, and
the same volumes: checkpoints under /runs/<run_id>/output, eval JSON written to
/runs/<run_id>/eval/<label>/.

From repo root; the track ($POSTTRAIN_TRACK, else the only one) picks image and GPU:

  # eval a finished run on its catalog benchmarks (from meta.json)
  modal run posttrain/modal/release_app.py::evaluate --run-id <run_id>
  # eval a baseline Hub model on the same tasks, same settings
  modal run posttrain/modal/release_app.py::evaluate --model mistralai/Ministral-3-3B-Base-2512 \
      --tasks gsm8k --label base
  # build the card locally (posttrain/scripts/build_model_card.py), then:
  modal run posttrain/modal/release_app.py::publish --run-id <run_id> --repo-id <user>/<name> \
      --card posttrain/runs/<run_id>/README.md            # prints the plan only
  modal run posttrain/modal/release_app.py::publish ... --yes   # uploads (private by default)

posttrain/ is mounted at /workspace/posttrain as in halo_app.py. Eval numbers are not a
claim until the track's POSTTRAINING.md freeze table is filled.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

# Locally the repo root; in the container (this file at /root) "/", harmless: there
# posttrain/ is importable from the image's PYTHONPATH=/workspace.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from posttrain.baselines import BaselineCache, sample_fingerprint  # noqa: E402
from posttrain.datasets.catalog_lib import judged_tasks, lm_eval_tasks, load_benchmarks  # noqa: E402
from posttrain.experiments import (  # noqa: E402
    COMPOSITE_LM_CLASSES,
    lm_eval_model_name,
    resolve_task_chat,
    resolve_task_limits,
    summary_limit,
)
from posttrain.hub.tasks.cyber.metrics import paired_metrics  # noqa: E402
from posttrain.launch import RUNS_REMOTE, read_trackio_series  # noqa: E402
from posttrain.layout import (  # noqa: E402
    CONTAINER_MOUNT_IGNORE,
    CONTAINER_REPO_ROOT,
    HUB_DIR,
    POSTTRAIN_DIR,
    TRACK_ENV,
    load_track,
    run_config_path,
)
from posttrain.providers import resolve_endpoint  # noqa: E402

TRAINING_CHART_PATH = "halo/training.png"

TRACK = load_track(student=os.environ.get("POSTTRAIN_STUDENT"))

APP_NAME = "halo-competition-release"
HF_CACHE_PATH = "/root/.cache/huggingface"
RUNS_PATH = RUNS_REMOTE

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("halo-competition-runs", create_if_missing=True)

image = (
    modal.Image.from_registry(TRACK.halo_image)
    # lm-eval extras: ifeval (langdetect, immutabledict). Do not let pip move torch.
    .pip_install("lm-eval[ifeval]>=0.4.9,<0.5", "pyyaml>=6", "trackio>=0.21.1,<1")
    .env(
        {
            "HF_HOME": HF_CACHE_PATH,
            "HUGGINGFACE_HUB_CACHE": f"{HF_CACHE_PATH}/hub",
            "HF_DATASETS_CACHE": f"{HF_CACHE_PATH}/datasets",
            TRACK_ENV: TRACK.name,
            "POSTTRAIN_STUDENT": os.environ.get("POSTTRAIN_STUDENT", ""),
        }
    )
    .add_local_dir(
        str(POSTTRAIN_DIR),
        remote_path=f"{CONTAINER_REPO_ROOT}/posttrain",
        ignore=(*CONTAINER_MOUNT_IGNORE, "datasets/out"),
    )
)

# The image mounts posttrain/ on PYTHONPATH. Only a file-based CLI entrypoint
# needs Modal's source mount, otherwise each function walks the entire package.
app = modal.App(APP_NAME, image=image, include_source=not __package__)
_hf_secret = modal.Secret.from_name("huggingface")
# JUDGE_API_KEY, JUDGE_MODEL or JUDGE_PROVIDER, optional JUDGE_BASE_URL: read by hub/tasks/aa_intelligence.
_judge_secret = modal.Secret.from_name("llm-judge")

# Files never uploaded: optimizer / RNG state, and anything that might hold a token.
_SKIP_UPLOAD = ("optimizer.pt", "scheduler.pt", "rng_state", ".env", "run.log")


# ---------------------------------------------------------------- helpers


def _find_model_dir(output: Path) -> Path:
    """Final save in output/, else the newest checkpoint-N/."""
    markers = ("adapter_config.json", "config.json")
    if any((output / m).is_file() for m in markers):
        return output
    ckpts = sorted(
        (p for p in output.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    for c in reversed(ckpts):
        if any((c / m).is_file() for m in markers):
            return c
    raise FileNotFoundError(f"no adapter_config.json / config.json under {output}")


def _resolve_run_checkpoint(run_dir: Path, checkpoint_path: str) -> Path:
    if not checkpoint_path:
        return _find_model_dir(run_dir / "output")
    checkpoint = Path(checkpoint_path).resolve()
    if not checkpoint.is_relative_to(run_dir.resolve()):
        raise ValueError("checkpoint_path must be inside the run directory")
    if not (checkpoint / "config.json").is_file() or (checkpoint / "adapter_config.json").exists():
        raise ValueError("checkpoint_path must contain a standalone model")
    return checkpoint


def _model_args(model_dir: Path | None, hub_model: str | None, base_override: str) -> dict:
    if hub_model:
        return {"pretrained": hub_model, "kind": "hub"}
    assert model_dir is not None
    adapter_cfg = model_dir / "adapter_config.json"
    args: dict = {"kind": "full", "pretrained": str(model_dir)}
    if adapter_cfg.is_file():
        base = base_override or json.loads(adapter_cfg.read_text())["base_model_name_or_path"]
        args = {"kind": "adapter", "pretrained": base, "peft": str(model_dir)}
    # Trained chat template travels with the saved tokenizer, if Halo saved one.
    if (model_dir / "tokenizer_config.json").is_file():
        args["tokenizer"] = str(model_dir)
    return args


_REGISTERED_COMPOSITES: set[str] = set()


def _ensure_composite_lm(name: str) -> None:
    """Register a composite backend once per worker and model type."""
    if name in _REGISTERED_COMPOSITES:
        return
    import transformers  # noqa: PLC0415 — lm-eval and transformers ship in the eval image
    from lm_eval.api.registry import register_model  # noqa: PLC0415
    from lm_eval.models.huggingface import HFLM  # noqa: PLC0415

    @register_model(name)
    class CompositeHFLM(HFLM):
        AUTO_MODEL_CLASS = getattr(transformers, COMPOSITE_LM_CLASSES[name])

    _REGISTERED_COMPOSITES.add(name)


def _fault_external_tables(model) -> None:
    """Pull mmap'd external-table pages into the host page cache before the first scored batch."""
    from halo.models.external_tables import named_external_tables

    page = 4096
    for _name, table in named_external_tables(model):
        for part in table.parts:
            # One element per page; a full contiguous copy would allocate the table on the heap.
            flat = part.reshape(-1)
            if flat.numel():
                stride = max(1, page // max(flat.element_size(), 1))
                _ = flat[::stride].sum().item()


def _qwen4_evaluator(args: dict, batch_size: str):
    """Use the same text tower, external n-gram table and tokenizer as Qwen4 SFT."""
    import torch
    from lm_eval.models.huggingface import HFLM
    from peft import PeftModel

    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.models.upstream.qwen4_processor import RELEASE_TOKENIZER_SUBFOLDER

    model, tokenizer = load_distributed_model(
        args["pretrained"],
        parallelism_config=ParallelismConfig(world_size=1, gpus_per_node=1, use_grouped_gemm=False),
        revision=args.get("revision"),
        text_only_model=True,
        tokenizer_subfolder=RELEASE_TOKENIZER_SUBFOLDER,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    if args.get("peft"):
        model = PeftModel.from_pretrained(model, args["peft"], is_trainable=False)
    model = model.eval()
    _fault_external_tables(model)
    if torch.cuda.is_available():
        allocated_gib = torch.cuda.memory_allocated() / (1024**3)
        print(f"qwen4 evaluator: cuda allocated {allocated_gib:.1f} GiB after load", flush=True)
    return HFLM(pretrained=model, tokenizer=tokenizer, backend="causal", batch_size=batch_size)


def _inkling2_evaluator(args: dict, batch_size: str):
    """Load Mini through Halo so from_pretrained dequantizes modelopt experts to bf16.

    lm-eval's string path calls AutoQuantizationConfig.from_dict on the release's modelopt
    claim, which transformers 5.26 cannot build. Halo's EP1 load dequantizes and drops that claim.
    """
    import torch
    from lm_eval.models.huggingface import HFLM
    from peft import PeftModel

    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model

    model, tokenizer = load_distributed_model(
        args["pretrained"],
        parallelism_config=ParallelismConfig(world_size=1, gpus_per_node=1, use_grouped_gemm=False),
        revision=args.get("revision"),
        dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    if args.get("peft"):
        model = PeftModel.from_pretrained(model, args["peft"], is_trainable=False)
    # The release names no pad token; the SFT recipe uses this literal for packed rows.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    model = model.eval()
    if torch.cuda.is_available():
        allocated_gib = torch.cuda.memory_allocated() / (1024**3)
        print(f"inkling2 evaluator: cuda allocated {allocated_gib:.1f} GiB after load", flush=True)
    return HFLM(pretrained=model, tokenizer=tokenizer, backend="causal", batch_size=batch_size)


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def _summarize(res: dict) -> dict:
    """Normalise lm-eval output into halo-eval/v1 per-task metrics.

    Groups (bbh_cot_fewshot, mmlu_pro, leaderboard_musr…) keep their aggregate row with n
    summed over leaf subtasks; each subtask row carries `parent` so the card can fold it.
    """
    n_samples = res.get("n-samples") or {}
    parent: dict[str, str] = {}
    leaves: dict[str, list[str]] = {}

    def _walk(group: str, subs: list[str], top: str) -> None:
        for s in subs:
            parent.setdefault(s, group)
            if s in (res.get("group_subtasks") or {}):
                _walk(s, res["group_subtasks"][s], top)
            else:
                leaves.setdefault(top, []).append(s)

    for group, subs in (res.get("group_subtasks") or {}).items():
        if group not in parent:  # top-level group
            _walk(group, subs, group)

    out: dict = {}
    for task, metrics in (res.get("results") or {}).items():
        vals: dict = {}
        for key, value in metrics.items():
            # lm-eval metric keys are "<metric>,<filter>"; skip alias/name/sample_len.
            if "," not in key or "_stderr," in key:
                continue
            name, _, filt = key.partition(",")
            stderr = metrics.get(f"{name}_stderr,{filt}")
            vals[key] = {
                "value": value if isinstance(value, (int, float)) else None,
                "stderr": stderr if isinstance(stderr, (int, float)) else None,
            }
        if task in leaves:
            subs = [n_samples.get(s) or {} for s in leaves[task]]
            n_eff = sum(s.get("effective") or 0 for s in subs) or None
            n_orig = sum(s.get("original") or 0 for s in subs) or None
        else:
            n = n_samples.get(task) or {}
            n_eff, n_orig = n.get("effective"), n.get("original")
        cfg = (res.get("configs") or {}).get(task) or {}
        if task in leaves and not cfg:
            cfg = (res.get("configs") or {}).get(leaves[task][0]) or {}
        if task in {"cyber_eval", "cyber_eval_validation"}:
            vals.update(paired_metrics(res["samples"][task]))
        out[task] = {
            "metrics": vals,
            "n": n_eff,
            "n_original": n_orig,
            "num_fewshot": cfg.get("num_fewshot"),
            "version": (res.get("versions") or {}).get(task),
            "parent": parent.get(task),
            "subtasks": len(leaves.get(task, [])) or None,
        }
    return out


# ---------------------------------------------------------------- remote


def _merge_eval_results(parts: list[dict]) -> dict:
    """Combine lm-eval result dicts from one call per limit group."""
    if not parts:
        return {}
    if len(parts) == 1:
        return parts[0]
    merged = {
        "results": {},
        "n-samples": {},
        "samples": {},
        "configs": {},
        "versions": {},
    }
    for part in parts:
        for key in ("results", "n-samples", "samples", "configs", "versions"):
            merged[key].update(part.get(key) or {})
    return merged


def _score_tasks(
    lm_eval, margs, model_revision, tokenizer, tokenizer_revision, missing, bench_map,
    batch_size, num_fewshot, limit, apply_chat_template, seed, cache,
    task_limits: dict[str, int] | None = None,
    task_chat: dict[str, bool] | None = None,
):
    model_args = {k: v for k, v in margs.items() if k != "kind"}
    model_args.update({"dtype": "bfloat16", "trust_remote_code": False})
    if model_revision:
        model_args["revision"] = model_revision
    if tokenizer:
        model_args["tokenizer"] = tokenizer
    if tokenizer_revision and tokenizer_revision != model_revision:
        raise ValueError("tokenizer_revision must match model_revision for the shared HF evaluator")

    unsafe = any(
        (bench_map.get(b) or {}).get("unsafe_code")
        for b in missing
    )
    if unsafe:
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"

    # Custom task YAMLs (hub/tasks/**) beside lm-eval's built-ins.
    from lm_eval.tasks import TaskManager

    task_manager = TaskManager(include_path=str(HUB_DIR / "tasks"))

    from transformers import AutoConfig  # noqa: PLC0415 — supplied by the eval image

    config = AutoConfig.from_pretrained(
        model_args["pretrained"],
        revision=model_args.get("revision") or "main",
        trust_remote_code=False,
    )
    model_name = lm_eval_model_name(getattr(config, "model_type", None))
    if config.model_type == "qwen4_moe":
        model_name = _qwen4_evaluator(model_args, batch_size)
        model_args = None
    elif config.model_type == "inkling2_loop":
        # Before COMPOSITE_LM_CLASSES: that path still string-loads and hits modelopt.
        model_name = _inkling2_evaluator(model_args, batch_size)
        model_args = None
    elif model_name in COMPOSITE_LM_CLASSES:
        _ensure_composite_lm(model_name)
        model_args["backend"] = "causal"

    limits = resolve_task_limits(missing, limit, task_limits)
    if task_chat is None:
        chat = resolve_task_chat(missing, apply_chat_template)
    else:
        chat = {task: bool(task_chat[task]) for task in missing}
    groups: dict[tuple[int, bool], list[str]] = {}
    for task in missing:
        groups.setdefault((limits[task], chat[task]), []).append(task)

    with tempfile.TemporaryDirectory() as scratch:
        prefix = None
        if cache and cache.responses:
            prefix = str(Path(scratch) / "baseline")
            cache.seed_responses(prefix)
        parts = []
        for (group_limit, group_chat), group_tasks in groups.items():
            parts.append(
                lm_eval.simple_evaluate(
                    use_cache=prefix,
                    model=model_name,
                    model_args=model_args,
                    tasks=group_tasks,
                    task_manager=task_manager,
                    num_fewshot=None if num_fewshot < 0 else num_fewshot,
                    batch_size=batch_size,
                    limit=group_limit or None,
                    log_samples=True,
                    apply_chat_template=group_chat,
                    fewshot_as_multiturn=group_chat and num_fewshot != 0,
                    random_seed=seed,
                    numpy_random_seed=seed,
                    torch_random_seed=seed,
                    fewshot_random_seed=seed,
                    confirm_run_unsafe_code=unsafe,
                )
            )
        return _merge_eval_results(parts)


def _evaluate(
    run_id: str = "",
    model: str = "",
    tasks: str = "",
    label: str = "",
    num_fewshot: int = -1,
    limit: int = 0,
    task_limits: dict | None = None,
    batch_size: str = "auto",
    apply_chat_template: bool = True,
    task_chat: dict | None = None,
    base_model: str = "",
    seed: int = 1234,
    model_revision: str = "",
    tokenizer: str = "",
    tokenizer_revision: str = "",
    reuse_baseline: bool = True,
    checkpoint_path: str = "",
    cache_only: bool = False,
) -> dict | None:
    """lm-eval one model. A baseline at a pinned commit is cached on the runs volume under a key of
    every setting and the evaluator's files, and returned from there when ``reuse_baseline``.

    Raises before any generation when a judge task is requested without the judge settings."""
    import lm_eval

    runs_vol.reload()
    if bool(run_id) == bool(model):
        raise ValueError("pass exactly one of --run-id (trained run) or --model (Hub baseline)")
    if checkpoint_path and not run_id:
        raise ValueError("checkpoint_path requires a trained run")

    bench_map = load_benchmarks()
    meta: dict = {}
    model_dir: Path | None = None
    if run_id:
        run_dir = Path(RUNS_PATH) / run_id
        meta = json.loads((run_dir / "meta.json").read_text())
        model_dir = _resolve_run_checkpoint(run_dir, checkpoint_path)
        out_root = run_dir / "eval"
    else:
        out_root = Path(RUNS_PATH) / "baselines" / _slug(model) / "eval"

    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    if not task_list:
        task_list, skipped = lm_eval_tasks(meta.get("eval_benchmarks") or [], bench_map)
        for reason in skipped:
            print(f"skip {reason}")
    if not task_list:
        raise ValueError("no lm-eval tasks: pass --tasks or run on a composed config")
    limits = resolve_task_limits(task_list, limit, task_limits)
    limit = summary_limit(limits)
    chat = (
        {task: bool(task_chat[task]) for task in task_list}
        if task_chat is not None
        else resolve_task_chat(task_list, apply_chat_template)
    )
    apply_chat_template = any(chat.values())
    judged = judged_tasks(task_list, bench_map)
    judge_model = None
    if judged:
        try:
            judge_model = resolve_endpoint(
                os.environ.get("JUDGE_PROVIDER", "openai"),
                model=os.environ.get("JUDGE_MODEL"),
                api_key=os.environ.get("JUDGE_API_KEY"),
            ).model
        except ValueError as err:
            raise ValueError(
                f"tasks {judged} are LLM-judged: run them through remote_evaluate_judged, whose Modal "
                f"secret `llm-judge` must configure the judge: {err}"
            ) from err

    cache = None
    if model and re.fullmatch(r"[0-9a-f]{40}", model_revision or ""):
        settings = {
            "model": model, "model_revision": model_revision, "tokenizer": tokenizer,
            "tokenizer_revision": tokenizer_revision, "tasks": task_list, "limit": limit,
            "task_limits": limits,
            "num_fewshot": num_fewshot, "batch_size": batch_size, "apply_chat_template": apply_chat_template,
            "task_chat": chat,
            "seed": seed, "lm_eval_version": getattr(lm_eval, "__version__", None), "halo_image": TRACK.halo_image,
            "judge_model": judge_model,
        }
        cache = BaselineCache(out_root.parent, settings, judged)
        if reuse_baseline:
            cache.lookup()
    elif model:
        print(f"baseline not cached: revision {model_revision or 'main'!r} is not a pinned commit")

    missing = cache.missing if cache else task_list
    if cache_only and missing:
        return None

    margs = _model_args(model_dir, model or None, base_model)
    started = datetime.now(timezone.utc)
    t0 = time.monotonic()
    res = _score_tasks(
        lm_eval, margs, model_revision, tokenizer, tokenizer_revision, missing, bench_map,
        batch_size, num_fewshot, limit, apply_chat_template, seed, cache,
        task_limits={task: limits[task] for task in missing},
        task_chat={task: chat[task] for task in missing},
    ) if missing else {}
    elapsed = time.monotonic() - t0

    label = label or started.strftime("%Y%m%dT%H%M%SZ")
    out_dir = out_root / _slug(label)
    if cache:
        out_dir = out_root / f"{_slug(label)}-{started:%Y%m%d%H%M%S%f}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for task, rows in (res.get("samples") or {}).items():
        with (out_dir / f"samples_{_slug(task)}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, default=str) + "\n")

    summary = {
        "schema": "halo-eval/v1",
        "subject": "run" if run_id else "baseline",
        "run_id": run_id or None,
        "label": label,
        "model": margs,
        "model_revision": model_revision,
        "tokenizer": tokenizer,
        "tokenizer_revision": tokenizer_revision,
        "sample_fingerprints": {
            task: sample_fingerprint(rows)
            for task, rows in (res.get("samples") or {}).items()
        },
        "harness": "lm-eval",
        "lm_eval_version": getattr(lm_eval, "__version__", None),
        "halo_image": TRACK.halo_image,
        "judge_model": judge_model,
        "tasks_requested": task_list,
        "limit": limit or None,
        "task_limits": limits,
        "apply_chat_template": apply_chat_template,
        "task_chat": chat,
        "num_fewshot_override": None if num_fewshot < 0 else num_fewshot,
        "seed": seed,
        "started_at": started.isoformat(),
        "elapsed_sec": round(elapsed, 1),
        "claim": False,
        "tasks": _summarize(res),
    }
    if cache:
        summary["batch_size"] = batch_size
        cache.merge(summary, out_dir)
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    if cache:
        cache.save(out_dir, missing)
    runs_vol.commit()
    if missing:
        hf_cache_vol.commit()
    summary["path"] = str(out_dir)
    return summary


_EVAL_RESOURCES = {
    "gpu": TRACK.gpu,
    "cpu": 8,
    "memory": TRACK.memory,
    "timeout": 4 * 60 * 60,
    "volumes": {HF_CACHE_PATH: hf_cache_vol, RUNS_PATH: runs_vol},
}


@app.function(**_EVAL_RESOURCES, secrets=[_hf_secret])
def remote_evaluate(**kwargs) -> dict:
    """``_evaluate`` for task lists with no LLM-judged task."""
    return _evaluate(**kwargs)


@app.function(**_EVAL_RESOURCES, secrets=[_hf_secret, _judge_secret])
def remote_evaluate_judged(**kwargs) -> dict:
    """``_evaluate`` with the `llm-judge` secret, for task lists holding a judged task."""
    return _evaluate(**kwargs)


@app.function(volumes={RUNS_PATH: runs_vol})
def lookup_baseline(**kwargs) -> dict | None:
    return _evaluate(cache_only=True, **kwargs)


@app.function(volumes={RUNS_PATH: runs_vol}, secrets=[_judge_secret])
def lookup_judged_baseline(**kwargs) -> dict | None:
    return _evaluate(cache_only=True, **kwargs)


def baseline_lookup_for(task_names: list[str]) -> modal.Function:
    return lookup_judged_baseline if judged_tasks(task_names, load_benchmarks()) else lookup_baseline


def evaluator_for(task_names: list[str]) -> modal.Function:
    """The Modal evaluation function a task list needs: judged when any of its tasks is."""
    return remote_evaluate_judged if judged_tasks(task_names, load_benchmarks()) else remote_evaluate


@app.function(
    cpu=1,
    memory=2048,
    timeout=600,
    volumes={RUNS_PATH: runs_vol},
    secrets=[_hf_secret],
)
def remote_card_context(run_id: str, repo_name: str, checkpoint_path: str = "") -> dict:
    """Repo id, weight bytes and Trackio series for the experiment model card."""
    from huggingface_hub import HfApi

    if not re.fullmatch(r"[a-zA-Z0-9._@-]+", run_id):
        raise ValueError("invalid run id")
    if not repo_name or any(c.isspace() for c in repo_name):
        raise ValueError("invalid repo name")
    runs_vol.reload()
    run_dir = Path(RUNS_PATH) / run_id
    model_dir = _resolve_run_checkpoint(run_dir, checkpoint_path)
    weights_bytes = sum(
        path.stat().st_size
        for path in model_dir.iterdir()
        if path.is_file() and not any(skip in path.name for skip in _SKIP_UPLOAD)
    )
    meta = {}
    meta_path = run_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    tracking = meta.get("trackio") if isinstance(meta.get("trackio"), dict) else {}
    project = tracking.get("project") or meta.get("track_id") or ""
    run_name = meta.get("trackio_name") or tracking.get("run") or ""
    trackio_dir = tracking.get("dir") or str(run_dir / "trackio")
    series = read_trackio_series(Path(trackio_dir), project=str(project), run_name=str(run_name))
    repo_id = repo_name if "/" in repo_name else f"{HfApi().whoami()['name']}/{repo_name}"
    return {"repo_id": repo_id, "weights_bytes": weights_bytes, "trackio_series": series}


@app.function(
    cpu=4,
    memory=16384,
    timeout=2 * 60 * 60,
    volumes={RUNS_PATH: runs_vol},
    secrets=[_hf_secret],
)
def remote_publish(
    run_id: str,
    repo_id: str,
    card: str,
    private: bool = True,
    revision: str = "",
    commit_message: str = "",
    comparison: str = "",
    training_png: bytes | None = None,
    checkpoint_path: str = "",
    experiment: dict | None = None,
) -> dict:
    from huggingface_hub import HfApi

    runs_vol.reload()
    run_dir = Path(RUNS_PATH) / run_id
    meta = json.loads((run_dir / "meta.json").read_text())
    model_dir = _resolve_run_checkpoint(run_dir, checkpoint_path)

    api = HfApi()
    if "/" not in repo_id:
        repo_id = f"{api.whoami()['name']}/{repo_id}"
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    # create_repo leaves an existing repo's visibility alone.
    if private and not api.repo_info(repo_id, repo_type="model").private:
        raise RuntimeError(f"{repo_id} is already public; pass --public to publish there")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for p in model_dir.iterdir():
            if p.is_file() and not any(s in p.name for s in _SKIP_UPLOAD):
                shutil.copy2(p, stage / p.name)
        (stage / "README.md").write_text(card, encoding="utf-8")

        # Provenance: the exact YAML, run meta, and eval summaries (not samples).
        prov = stage / "halo"
        prov.mkdir()
        (prov / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        if comparison:
            (prov / "comparison.json").write_text(comparison if comparison.endswith("\n") else comparison + "\n")
        cfg = Path(meta["config_snapshot"]) if meta.get("config_snapshot") else run_config_path(meta)
        if cfg.is_file():
            shutil.copy2(cfg, prov / "config.yaml")
        if experiment:
            (prov / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n")
        if training_png:
            chart = stage / TRAINING_CHART_PATH
            chart.parent.mkdir(parents=True, exist_ok=True)
            chart.write_bytes(training_png)
        for res in (run_dir / "eval").glob("*/results.json"):
            dst = stage / "eval" / res.parent.name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(res, dst / "results.json")

        files = sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file())
        info = api.upload_folder(
            repo_id=repo_id,
            folder_path=str(stage),
            revision=revision or None,
            commit_message=commit_message or f"Halo run {run_id}",
            delete_patterns=[
                "adapter_config.json", "adapter_model.*", "model.safetensors",
                "model-*-of-*.safetensors", "model.safetensors.index.json",
            ] if checkpoint_path else None,
        )
    return {"repo_id": repo_id, "private": private, "files": files, "commit": str(info)}


# ---------------------------------------------------------------- local


@app.local_entrypoint()
def evaluate(
    run_id: str = "",
    model: str = "",
    tasks: str = "",
    label: str = "",
    num_fewshot: int = -1,
    limit: int = 0,
    batch_size: str = "auto",
    no_chat_template: bool = False,
    base_model: str = "",
    seed: int = 1234,
) -> None:
    """lm-eval on one GPU of the track's type. --limit > 0 is a smoke: the card never puts it in model-index."""
    task_names = [t.strip() for t in tasks.split(",") if t.strip()]
    if not task_names and run_id:
        meta = json.loads(b"".join(runs_vol.read_file(f"{run_id}/meta.json")))
        task_names, _ = lm_eval_tasks(meta.get("eval_benchmarks") or [], load_benchmarks())
    summary = evaluator_for(task_names).remote(
        run_id=run_id,
        model=model,
        tasks=tasks,
        label=label,
        num_fewshot=num_fewshot,
        limit=limit,
        batch_size=batch_size,
        apply_chat_template=not no_chat_template,
        base_model=base_model,
        seed=seed,
    )
    print(json.dumps(summary, indent=2, default=str))
    rel = summary["path"].removeprefix(RUNS_PATH + "/")
    print(f"\nfetch: modal volume get halo-competition-runs {rel} runs/{rel}")


@app.local_entrypoint()
def publish(
    run_id: str,
    repo_id: str,
    card: str,
    public: bool = False,
    revision: str = "",
    yes: bool = False,
) -> None:
    """Upload checkpoint + card + provenance. Prints the plan unless --yes."""
    text = Path(card).read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise SystemExit(f"{card} has no YAML front matter; build it with scripts/build_model_card.py")
    plan = {
        "run_id": run_id,
        "repo_id": repo_id,
        "visibility": "public" if public else "private",
        "card": card,
        "revision": revision or "main",
    }
    print(json.dumps(plan, indent=2))
    if not yes:
        print("\nplan only — re-run with --yes to upload.")
        return
    print(json.dumps(remote_publish.remote(
        run_id=run_id, repo_id=repo_id, card=text, private=not public, revision=revision
    ), indent=2))


@app.function(**_EVAL_RESOURCES, secrets=[_hf_secret])
def cyber_workflows(
    run_id: str, revision: str, n_tasks: int = -1, teams: bool = False, heldout_split: str = ""
) -> dict:
    """Compare Qwen4 with its LoRA adapter on the same simulated ticket workflows."""
    from lm_eval.api.instance import Instance  # noqa: PLC0415

    from posttrain.hub.agentic import cyber, cyber_eval  # noqa: PLC0415

    if not re.fullmatch(r"[a-zA-Z0-9_@.-]+", run_id) or run_id in {".", ".."}:
        raise ValueError("Expected a single training run ID")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Supply the pinned base revision")
    if heldout_split:
        if teams or n_tasks != -1 or heldout_split not in {"validation", "test"}:
            raise ValueError("Choose --heldout-split validation or test without --teams or --n-tasks")
        benchmark = "cyber_eval_agent_v1"
    else:
        n_tasks = 3 if n_tasks == -1 else n_tasks
        if not 1 <= n_tasks <= len(cyber.CASES) or (teams and n_tasks not in (3, 6)):
            raise ValueError("Choose 1 to 6 workflows or 3 or 6 workflows per team")
        benchmark = "cyber_teams_v1" if teams else "cyber_workflows_v1"
    runs_vol.reload()
    run = Path(RUNS_PATH) / run_id
    meta = json.loads((run / "meta.json").read_text())
    if meta["student_id"] != "qwen4-35b-a3b" or meta["exit_code"] != 0:
        raise ValueError("Expected a successful Qwen4-35B-A3B training run")
    args = _model_args(_resolve_run_checkpoint(run, ""), None, "Qwen/Qwen4-35B-A3B")
    if args["kind"] != "adapter":
        raise ValueError("This paired evaluation requires a LoRA checkpoint")
    lm = _qwen4_evaluator({**args, "revision": revision}, "1")

    def choose(prompt, letters):
        requests = [Instance(request_type="loglikelihood", doc={}, arguments=(prompt, " " + letter), idx=i)
                    for i, letter in enumerate(letters)]
        scores = lm.loglikelihood(requests)
        return max(zip(letters, scores, strict=True), key=lambda item: item[1][0])[0]

    def score():
        if heldout_split:
            return cyber_eval.evaluate(choose, heldout_split)
        return cyber.evaluate_teams(choose, n_tasks) if teams else cyber.evaluate(choose, n_tasks)

    with lm.model.disable_adapter():
        base = score()
    tuned = score()
    result = {"benchmark": benchmark, "run_id": run_id, "revision": revision,
              "base": base, "tuned": tuned, "claim": False}
    dest = run / "eval" / datetime.now(timezone.utc).strftime("cyber-workflows-%Y%m%dT%H%M%S%fZ")
    dest.mkdir(parents=True)
    (dest / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    runs_vol.commit()
    print(json.dumps(result, indent=2))
    return result
