"""Run and resume matched baseline, Halo training and checkpoint evaluation on Modal."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import modal
from ruamel.yaml import YAML

# Locally the repo root; in the container (this file at /root) "/", harmless: there
# posttrain/ is importable from the image's PYTHONPATH=/workspace.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from posttrain.experiments import (  # noqa: E402
    compare_evaluations,
    load_eval_spec,
    resolve_task_limits,
    stack_method_refusal,
    summary_limit,
)
from posttrain.launch import TRACKIO_RUN_MODES, adapter_from_config, hub_repo_name  # noqa: E402
from posttrain.layout import POSTTRAIN_DIR, REPO_ROOT, checkout_relative  # noqa: E402
from posttrain.limits import parse_row_limit  # noqa: E402
from posttrain.scripts.sync_trackio import refresh_local  # noqa: E402
from posttrain.tracking import publish_comparison, volume_snapshot  # noqa: E402
from posttrain.modal import halo_app, release_app  # noqa: E402

# The image mounts posttrain/ on PYTHONPATH. Only a file-based CLI entrypoint
# needs Modal's source mount, otherwise each function walks the entire package.
app = modal.App("halo-competition-experiments", include_source=not __package__)
app.include(halo_app.app)
app.include(release_app.app)
TRACK = halo_app.TRACK


def _dump_yaml(value: dict) -> str:
    stream = io.StringIO()
    YAML().dump(value, stream)
    return stream.getvalue()


def _source_digest() -> str:
    digest = hashlib.sha256()
    for folder in ("modal", "scripts", "hub", "datasets", "tracks"):
        for path in sorted((POSTTRAIN_DIR / folder).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".yaml", ".jinja", ".j2", ".jsonl"}:
                digest.update(str(path.relative_to(POSTTRAIN_DIR)).encode())
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
    for name in ("experiments.py", "launch.py", "tracking.py", "layout.py", "limits.py", "merge_checkpoint.py"):
        digest.update((POSTTRAIN_DIR / name).read_bytes())
    return digest.hexdigest()


@app.function(image=release_app.image, secrets=[modal.Secret.from_name("huggingface")])
def resolve_model_revision(model: str, revision: str) -> str:
    from huggingface_hub import HfApi  # noqa: PLC0415 — dependency is supplied by the remote image

    sha = HfApi().model_info(model, revision=revision or "main").sha
    if not sha:
        raise ValueError(f"cannot resolve revision for {model}")
    return sha


def _write_artifacts(root: Path, state: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / "state.tmp"
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(root / "state.json")
    (root / "training-config.yaml").write_text(state["training_config"])
    for index, text in enumerate(state.get("training_configs") or []):
        (root / f"training-config-stage-{index}.yaml").write_text(text)
    (root / "evaluation-spec.yaml").write_text(_dump_yaml(state["eval_spec"]))
    provenance = {key: state[key] for key in (
        "experiment_id", "request", "source_commit", "source_dirty", "dataset_revision_policy"
    )}
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for key, result in state["results"].items():
        subject, separator, seed = key.partition("-")
        if subject in {"baseline", "intermediate", "trained"} and separator:
            folder = root / subject
            folder.mkdir(exist_ok=True)
            (folder / f"seed-{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
    if state.get("comparison"):
        (root / "comparison.json").write_text(json.dumps(state["comparison"], indent=2) + "\n")


@app.function(image=release_app.image, volumes={"/runs": release_app.runs_vol})
def save_experiment(state: dict) -> None:
    experiment_id = state["experiment_id"]
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", experiment_id):
        raise ValueError("invalid experiment id")
    release_app.runs_vol.reload()
    _write_artifacts(Path("/runs/experiments") / experiment_id, state)
    release_app.runs_vol.commit()
    if state.get("comparison") and state["request"].get("trackio"):
        with volume_snapshot(release_app.runs_vol, Path("/runs/trackio"), TRACK.track_id) as scratch:
            publish_comparison(scratch, TRACK.track_id, state)


def _save(root: Path, state: dict) -> None:
    _write_artifacts(root, state)
    save_experiment.remote(state)
    if state.get("comparison") and state["request"].get("trackio") and not state.get("hf_publish"):
        refresh_local(release_app.runs_vol, TRACK.track_id)


def _call(root: Path, state: dict, key: str, function, **kwargs) -> dict | str:
    if key in state["results"]:
        return state["results"][key]
    pending = state.get("pending")
    if pending:
        if pending["key"] != key:
            raise ValueError(f"resume pending stage {pending['key']} first")
        call = modal.FunctionCall.from_id(pending["call_id"])
    else:
        call = function.spawn(**kwargs)
        state["pending"] = {"key": key, "call_id": call.object_id}
        _save(root, state)
    result = call.get()
    state["results"][key] = result
    if key in {"train", "train-0"} and isinstance(result, dict) and result.get("trackio"):
        refresh_local(halo_app.runs_vol, TRACK.track_id)
    state.pop("pending", None)
    _save(root, state)
    return result


def _baseline_identity(state: dict) -> tuple[str, str]:
    if "baseline_model" in state and "baseline_revision" in state:
        return state["baseline_model"], state["baseline_revision"]
    first_config = (state.get("training_configs") or [state["training_config"]])[0]
    training = YAML(typ="safe").load(first_config)
    return training["model_name_or_path"], training["model_revision"]


def _score(root: Path, state: dict, subject: str, reuse_baseline: bool = True) -> list[dict]:
    spec = state["eval_spec"]
    model, revision = _baseline_identity(state)
    saved = state["results"]
    checkpoint_path = saved.get("merge-0" if subject == "intermediate" else "merge-final")
    training_key = "train-0" if subject == "intermediate" else "train"
    results = []
    for seed in spec["seeds"]:
        key = f"{subject}-{seed}"
        kwargs = {
            "model": model if subject == "baseline" else "",
            "run_id": "" if subject == "baseline" else saved[training_key]["run_id"],
            "tasks": ",".join(spec["tasks"]),
            "seed": seed,
            "label": f"{state['experiment_id']}-{key}",
            "limit": spec["limit"],
            "task_limits": spec.get("limits") or resolve_task_limits(spec["tasks"], spec["limit"]),
            "num_fewshot": spec["num_fewshot"],
            "batch_size": spec["batch_size"],
            "apply_chat_template": spec["apply_chat_template"],
            "task_chat": spec.get("task_chat"),
            "base_model": model,
            "model_revision": revision,
            "tokenizer": model,
            "tokenizer_revision": revision,
        }
        if subject == "baseline":
            kwargs["reuse_baseline"] = reuse_baseline
            if (reuse_baseline and key not in saved and not state.get("pending")
                    and re.fullmatch(r"[0-9a-f]{40}", revision or "")):
                cached = release_app.baseline_lookup_for(spec["tasks"]).remote(**kwargs)
                if cached is not None:
                    saved[key] = cached
                    _save(root, state)
                    results.append(cached)
                    continue
        elif checkpoint_path:
            kwargs["checkpoint_path"] = checkpoint_path
        results.append(_call(root, state, key, release_app.evaluator_for(spec["tasks"]), **kwargs))
    return results


_FRENCH_DOMAINS = {
    "insurance", "banking", "health_docs", "admin", "utilities", "fr_regulated", "language",
}


def _stage_records(state: dict) -> list[dict]:
    records = []
    configs = state.get("training_configs") or [state["training_config"]]
    methods = state["request"].get("methods") or [state["request"]["method"]]
    for method, text in zip(methods, configs, strict=True):
        cfg = YAML(typ="safe").load(text)
        records.append({
            "method": method,
            "adapter": adapter_from_config(cfg if isinstance(cfg, dict) else {}),
            "config": cfg if isinstance(cfg, dict) else {},
        })
    return records


def _publish_experiment_card(root: Path, state: dict) -> None:
    """Write the matched base/tuned card and upload it with the checkpoint when Hub push is on."""
    from posttrain.scripts.build_model_card import write_card_artifacts  # noqa: PLC0415 — jinja2 and huggingface_hub are the hub group

    train = dict(state["results"]["train"])
    if preset := state["request"].get("budget_preset"):
        train["budget_preset"] = preset
    stages = _stage_records(state)
    train["stages"] = [{"method": s["method"], "adapter": s["adapter"]} for s in stages]
    if stages:
        train["method"] = stages[-1]["method"]
        train["adapter"] = stages[-1]["adapter"]
    final_cfg = YAML(typ="safe").load(state["training_config"])
    checkpoint_path = state["results"].get("merge-final", "")
    checkpoint_args = {"checkpoint_path": checkpoint_path} if checkpoint_path else {}
    experiment_args = {}
    if checkpoint_path:
        train["base_model"], train["base_revision"] = _baseline_identity(state)
        train["artifact_kind"] = "full" if train["adapter"] == "full" else "merged"
        experiment_args["experiment"] = {
            "experiment_id": state["experiment_id"],
            "base_model": train["base_model"],
            "base_revision": train["base_revision"],
            "artifact_kind": train["artifact_kind"],
            "stages": stages,
            "eval_spec": state["eval_spec"],
        }
    (root / "meta.json").write_text(json.dumps(train, indent=2) + "\n")
    settings = halo_app._push_settings()
    repo_name = settings["repo"] or hub_repo_name(train, config=final_cfg, stages=stages)
    context = release_app.remote_card_context.remote(train["run_id"], repo_name, **checkpoint_args)
    domain = train.get("domain") or ""
    card_path, chart_path = write_card_artifacts(argparse.Namespace(
        run_dir=str(root),
        repo_id=context["repo_id"],
        status="experiment",
        baseline=[],
        comparison=str(root / "comparison.json"),
        baseline_name="Base model",
        license="",
        language=["fr"] if domain in _FRENCH_DOMAINS else ["en"],
        tag=[],
        limitation=[],
        title="",
        summary="",
        weights_bytes=context["weights_bytes"],
        trackio_series=context.get("trackio_series"),
        offline=False,
        out="",
    ), out=root / "README.md")
    training_png = chart_path.read_bytes() if chart_path is not None else None
    if not settings["push"]:
        state["hf_publish"] = {"status": "disabled", "card": str(card_path)}
        _save(root, state)
        sys.stdout.write(f"model card: {card_path}\nHub push disabled (HALO_HF_PUSH=0)\n")
        return
    published = release_app.remote_publish.remote(
        run_id=train["run_id"],
        repo_id=context["repo_id"],
        card=card_path.read_text(encoding="utf-8"),
        private=not settings["public"],
        comparison=(root / "comparison.json").read_text(encoding="utf-8"),
        training_png=training_png,
        commit_message=f"Halo experiment {state['experiment_id']}",
        **checkpoint_args,
        **experiment_args,
    )
    state["hf_publish"] = published
    _save(root, state)
    sys.stdout.write(f"model card: https://huggingface.co/{published['repo_id']}\n")


def _retry_pending(root: Path, state: dict) -> None:
    pending = state.get("pending")
    if not pending:
        raise ValueError("no pending call to retry")
    call = modal.FunctionCall.from_id(pending["call_id"])
    graph = call.get_call_graph()
    if len(graph) != 1 or graph[0].status.name not in {"FAILURE", "INIT_FAILURE", "TERMINATED", "TIMEOUT"}:
        raise ValueError("retry requires a confirmed failed, terminated or timed-out call")
    state.setdefault("failed_calls", []).append({**pending, "status": graph[0].status.name})
    state.pop("pending")
    _save(root, state)


def _parse_stages(stages_json: str) -> list[dict]:
    raw = json.loads(stages_json)
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError("stages must be a JSON list of exactly two stage objects")
    stages = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"stages[{index}] must be an object")
        for field in ("config", "method", "max_steps"):
            if field not in item:
                raise ValueError(f"stages[{index}] missing {field}")
        method = item["method"]
        if message := stack_method_refusal(index, method):
            raise ValueError(message)
        max_steps = item["max_steps"]
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError(f"stages[{index}].max_steps must be a nonnegative integer")
        config_path = TRACK.config_path(str(item["config"]))
        stages.append({
            "config": checkout_relative(config_path),
            "config_text": config_path.read_text(encoding="utf-8"),
            "method": method,
            "max_steps": max_steps,
        })
    return stages


def _freeze_stage(text: str, *, max_steps: int, pin_revision: bool) -> dict:
    training = YAML(typ="safe").load(text)
    if not isinstance(training, dict):
        raise ValueError("training config must be a mapping")
    model = training.get("model_name_or_path")
    if not isinstance(model, str) or not model:
        raise ValueError("training config must name a Hub model")
    if training.get("eval_strategy", "no") != "no" and not training.get("eval_on_start"):
        raise ValueError("a held-out eval needs eval_on_start: true, so step 0 scores the base model")
    if pin_revision:
        training["model_revision"] = resolve_model_revision.remote(
            model, training.get("model_revision") or "main"
        )
    else:
        training.pop("model_revision", None)
    training["seed"] = training.get("seed", 42)
    training["report_to"] = "none"
    if max_steps:
        training["max_steps"] = max_steps
    return training


def _run_stack(
    *,
    stages: list[dict],
    request: dict,
    spec: dict,
    stage: str,
    resume: str,
    retry_failed: bool,
    report_to_none: bool,
    trackio: bool,
    trackio_run: str,
    rerun_baseline: bool,
    train_limit: str,
    heldout_limit: str,
    nproc: int = 1,
) -> None:
    stamp = f"{TRACK.name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    tag = request.get("tag") or ""
    experiment_id = resume or (f"{tag}-{stamp}" if tag else stamp)
    root = POSTTRAIN_DIR / "runs" / "experiments" / experiment_id
    if resume:
        state = json.loads((root / "state.json").read_text())
        if state["request"] != request:
            raise ValueError("experiment inputs or workshop code changed; start a new experiment")
        if retry_failed:
            _retry_pending(root, state)
    else:
        if stage not in {"all", "baseline"}:
            raise ValueError("start with baseline or all; later stages require --resume")
        frozen_stages = []
        for index, item in enumerate(stages):
            training = _freeze_stage(
                item["config_text"],
                max_steps=item["max_steps"],
                pin_revision=index == 0,
            )
            frozen = _dump_yaml(training)
            sys.stdout.write(
                halo_app.remote_parse_config.remote(
                    item["method"], item["config"], trackio, frozen,
                    train_limit=train_limit if stage == "all" else "",
                    heldout_limit=heldout_limit if stage == "all" else "",
                )
                + "\n"
            )
            frozen_stages.append(frozen)
        first = YAML(typ="safe").load(frozen_stages[0])
        state = {
            "schema": "halo-experiment/v1",
            "experiment_id": experiment_id,
            "request": request,
            "eval_spec": spec,
            "training_config": frozen_stages[0],
            "training_configs": frozen_stages,
            "baseline_model": first["model_name_or_path"],
            "baseline_revision": first["model_revision"],
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
            ).strip(),
            "source_dirty": bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
                ).strip()
            ),
            "results": {},
            "claim": False,
            "dataset_revision_policy": (
                "Dataset references are preserved from the recipe; "
                "unpinned references remain unpinned."
            ),
        }
        _save(root, state)

    sys.stdout.write(f"experiment: {experiment_id}\nlocal artifacts: {root}\n")
    if trackio:
        sys.stdout.write(f"trackio: project={TRACK.track_id} under /runs/<run id>/trackio\n")
    else:
        sys.stdout.write("trackio: off\n")
    sys.stdout.flush()

    if stage in {"all", "baseline"}:
        _score(root, state, "baseline", reuse_baseline=not rerun_baseline)

    if stage in {"all", "train"}:
        if any(f"baseline-{seed}" not in state["results"] for seed in spec["seeds"]):
            raise ValueError("complete the baseline stage before training")
        first = stages[0]
        _call(
            root,
            state,
            "train-0",
            halo_app.remote_launch,
            method=first["method"],
            config=first["config"],
            arm=f"{experiment_id}-stage0",
            config_text=state["training_configs"][0],
            report_to_none=report_to_none,
            trackio=trackio,
            trackio_run=trackio_run,
            push_settings={"push": False},
            max_steps=0,
            train_limit=train_limit,
            heldout_limit=heldout_limit,
            nproc=nproc,
        )
        merged = _call(
            root,
            state,
            "merge-0",
            halo_app.remote_merge_checkpoint,
            run_id=state["results"]["train-0"]["run_id"],
            base_revision=_baseline_identity(state)[1],
        )
        if "train" not in state["results"]:
            second = YAML(typ="safe").load(state["training_configs"][1])
            second["model_name_or_path"] = merged
            second.pop("model_revision", None)
            state["training_configs"][1] = _dump_yaml(second)
            state["training_config"] = state["training_configs"][1]
            _save(root, state)
            sys.stdout.write(
                halo_app.remote_parse_config.remote(
                    stages[1]["method"], stages[1]["config"], trackio, state["training_config"]
                )
                + "\n"
            )
        _call(
            root,
            state,
            "train",
            halo_app.remote_launch,
            method=stages[1]["method"],
            config=stages[1]["config"],
            arm=f"{experiment_id}-stage1",
            config_text=state["training_config"],
            report_to_none=report_to_none,
            trackio=trackio,
            trackio_run=trackio_run,
            push_settings={"push": False},
            max_steps=0,
            train_limit=train_limit,
            heldout_limit=heldout_limit,
            nproc=nproc,
        )

    if stage in {"all", "evaluate"}:
        if "train" not in state["results"]:
            raise ValueError("complete training before checkpoint evaluation")
        _call(
            root,
            state,
            "merge-final",
            halo_app.remote_merge_checkpoint,
            run_id=state["results"]["train"]["run_id"],
        )
        _score(root, state, "intermediate")
        _score(root, state, "trained")

    if stage in {"all", "compare"}:
        if any(
            f"{subject}-{seed}" not in state["results"]
            for subject in ("baseline", "intermediate", "trained")
            for seed in spec["seeds"]
        ):
            raise ValueError("complete all baseline, intermediate and trained evaluations before comparing")
        before = [state["results"][f"baseline-{seed}"] for seed in spec["seeds"]]
        intermediate = [state["results"][f"intermediate-{seed}"] for seed in spec["seeds"]]
        after = [state["results"][f"trained-{seed}"] for seed in spec["seeds"]]
        comparison = compare_evaluations(before, after)
        comparison["base_to_intermediate"] = compare_evaluations(before, intermediate)
        comparison["intermediate_to_final"] = compare_evaluations(
            [{**result, "subject": "baseline"} for result in intermediate], after
        )
        heldout = state["results"]["train"].get("heldout_loss")
        if heldout is None and YAML(typ="safe").load(state["training_config"]).get(
            "eval_strategy", "no"
        ) != "no":
            raise ValueError(
                "training config evaluates a held-out split, but the run recorded no held-out loss"
            )
        comparison.update({
            "experiment_id": experiment_id,
            "run_id": state["results"]["train"]["run_id"],
            "heldout_loss": heldout,
        })
        state["comparison"] = comparison
        _save(root, state)
        sys.stdout.write(json.dumps(comparison, indent=2) + "\n")
        if comparison.get("schema") == "halo-comparison/v1" and not state.get("hf_publish", {}).get("commit"):
            _publish_experiment_card(root, state)


@app.local_entrypoint()
def run(
    config: str = "",
    eval_spec: str = "",
    max_steps: int = 10,
    method: str = "sft",
    stages: str = "",
    stage: str = "all",
    resume: str = "",
    retry_failed: bool = False,
    report_to_none: bool = False,
    trackio: bool = True,
    trackio_run: str = "unique",
    rerun_baseline: bool = False,
    train_limit: str = "",
    heldout_limit: str = "",
    eval_limit: str = "",
    eval_tasks: str = "",
    tag: str = "",
    budget_preset: str = "",
    nproc: int = 1,
) -> None:
    """Stages: baseline, train, evaluate, compare, or all. Resume by experiment id.

    Pass ``--config`` for a single recipe, or ``--stages`` as a JSON list of two
    ``{config, method, max_steps}`` objects for SFT/distill then DPO/offline GRPO.
    The baseline of a pinned base model is read from the runs volume when an earlier run
    evaluated it with the same settings and evaluator; ``--rerun-baseline`` evaluates it again.
    ``--nproc`` is the training launch's process count; it must match POSTTRAIN_GPUS (``--gpus``).
    """
    if nproc < 1:
        raise ValueError("nproc must be a positive integer")
    started = os.environ.get("POSTTRAIN_DEPLOY_START")
    if started:
        elapsed = datetime.now(UTC).timestamp() - int(started)
        print(f"Modal app ready after {elapsed:.1f}s. Checking experiment inputs.", flush=True)
    if stage not in {"all", "baseline", "train", "evaluate", "compare"}:
        raise ValueError("stage must be all, baseline, train, evaluate or compare")
    if trackio_run not in TRACKIO_RUN_MODES:
        raise ValueError(f"trackio_run must be one of {TRACKIO_RUN_MODES}")
    for limit in (train_limit, heldout_limit, eval_limit):
        if limit:
            parse_row_limit(limit)
    if retry_failed and not resume:
        raise ValueError("retry_failed requires --resume")
    if bool(stages) == bool(config):
        raise ValueError("pass exactly one of --config or --stages")
    if not eval_spec:
        raise ValueError("pass --eval-spec for the experiment")
    if budget_preset and (stages or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", budget_preset)):
        raise ValueError("use a lowercase budget preset name for a single-stage experiment")
    if tag and not re.fullmatch(r"[a-zA-Z0-9._-]+", tag):
        raise ValueError("tag must be letters, digits, '.', '_' or '-'")
    trackio = trackio and not report_to_none
    report_to_none = not trackio
    spec_path = Path(eval_spec)
    if not spec_path.is_file():
        spec_path = REPO_ROOT / eval_spec
    spec = load_eval_spec(spec_path)
    if eval_tasks:
        tasks = [part.strip() for part in eval_tasks.split(",") if part.strip()]
        if not tasks or len(set(tasks)) != len(tasks):
            raise ValueError("eval_tasks must be a nonempty unique comma-separated list")
        spec["tasks"] = tasks
    if eval_limit:
        # One CLI number replaces every task; presets stop passing this.
        spec["limits"] = resolve_task_limits(spec["tasks"], parse_row_limit(eval_limit))
        spec["limit"] = summary_limit(spec["limits"])
    elif eval_tasks:
        # Task list changed; keep a uniform scalar when every previous cap matched.
        previous = spec.get("limits") or {}
        values = set(previous.values()) if previous else {int(spec.get("limit") or 0)}
        scalar = next(iter(values)) if len(values) == 1 else 0
        spec["limits"] = resolve_task_limits(spec["tasks"], scalar)
        spec["limit"] = summary_limit(spec["limits"])

    if stages:
        parsed = _parse_stages(stages)
        request = {
            "stages": [
                {
                    "config": item["config"],
                    "config_text": item["config_text"],
                    "method": item["method"],
                    "max_steps": item["max_steps"],
                }
                for item in parsed
            ],
            "methods": [item["method"] for item in parsed],
            "method": parsed[-1]["method"],
            "eval_spec": spec,
            "track": TRACK.name,
            "image": TRACK.halo_image,
            "source_digest": _source_digest(),
            "trackio": trackio,
            "train_limit": train_limit,
            "heldout_limit": heldout_limit,
            "tag": tag or None,
            **({"nproc": nproc} if nproc > 1 else {}),
        }
        if resume and not re.fullmatch(r"[a-zA-Z0-9._-]+", resume):
            raise ValueError("resume must be an experiment id")
        _run_stack(
            stages=parsed,
            request=request,
            spec=spec,
            stage=stage,
            resume=resume,
            retry_failed=retry_failed,
            report_to_none=report_to_none,
            trackio=trackio,
            trackio_run=trackio_run,
            rerun_baseline=rerun_baseline,
            train_limit=train_limit,
            heldout_limit=heldout_limit,
            nproc=nproc,
        )
        return

    if max_steps < 0:
        raise ValueError("max_steps must be nonnegative; 0 uses the recipe budget")
    config_path = TRACK.config_path(config)
    original = config_path.read_text()
    request = {
        "config": checkout_relative(config_path),
        "config_text": original,
        "eval_spec": spec,
        "max_steps": max_steps,
        "method": method,
        "track": TRACK.name,
        "image": TRACK.halo_image,
        "source_digest": _source_digest(),
        "trackio": trackio,
        "train_limit": train_limit,
        "heldout_limit": heldout_limit,
        "tag": tag or None,
        **({"budget_preset": budget_preset} if budget_preset else {}),
        **({"nproc": nproc} if nproc > 1 else {}),
    }
    if resume and not re.fullmatch(r"[a-zA-Z0-9._-]+", resume):
        raise ValueError("resume must be an experiment id")
    stamp = f"{TRACK.name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    experiment_id = resume or (f"{tag}-{stamp}" if tag else stamp)
    root = POSTTRAIN_DIR / "runs" / "experiments" / experiment_id
    if resume:
        state = json.loads((root / "state.json").read_text())
        if state["request"] != request:
            raise ValueError("experiment inputs or workshop code changed; start a new experiment")
        if retry_failed:
            _retry_pending(root, state)
    else:
        if stage not in {"all", "baseline"}:
            raise ValueError("start with baseline or all; later stages require --resume")
        training = _freeze_stage(original, max_steps=max_steps, pin_revision=True)
        frozen = _dump_yaml(training)
        sys.stdout.write(
            halo_app.remote_parse_config.remote(
                method, request["config"], trackio, frozen,
                train_limit=train_limit if stage == "all" else "",
                heldout_limit=heldout_limit if stage == "all" else "",
            ) + "\n"
        )
        state = {
            "schema": "halo-experiment/v1",
            "experiment_id": experiment_id,
            "request": request,
            "eval_spec": spec,
            "training_config": frozen,
            "baseline_model": training["model_name_or_path"],
            "baseline_revision": training["model_revision"],
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
            ).strip(),
            "source_dirty": bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
                ).strip()
            ),
            "results": {},
            "claim": False,
            "dataset_revision_policy": (
                "Dataset references are preserved from the recipe; "
                "unpinned references remain unpinned."
            ),
        }
        _save(root, state)
    sys.stdout.write(f"experiment: {experiment_id}\nlocal artifacts: {root}\n")
    if trackio:
        sys.stdout.write(f"trackio: project={TRACK.track_id} under /runs/<run id>/trackio\n")
    else:
        sys.stdout.write("trackio: off\n")
    sys.stdout.flush()
    if stage in {"all", "baseline"}:
        _score(root, state, "baseline", reuse_baseline=not rerun_baseline)
    if stage in {"all", "train"}:
        if any(f"baseline-{seed}" not in state["results"] for seed in spec["seeds"]):
            raise ValueError("complete the baseline stage before training")
        _call(
            root,
            state,
            "train",
            halo_app.remote_launch,
            method=method,
            config=request["config"],
            arm=experiment_id,
            config_text=state["training_config"],
            report_to_none=report_to_none,
            trackio=trackio,
            trackio_run=trackio_run,
            push_settings={"push": False},
            max_steps=0,
            train_limit=train_limit,
            heldout_limit=heldout_limit,
            nproc=nproc,
        )
    if stage in {"all", "evaluate"}:
        if "train" not in state["results"]:
            raise ValueError("complete training before checkpoint evaluation")
        _score(root, state, "trained")
    if stage in {"all", "compare"}:
        if any(
            f"{subject}-{seed}" not in state["results"]
            for subject in ("baseline", "trained")
            for seed in spec["seeds"]
        ):
            raise ValueError("complete all baseline and trained evaluations before comparing")
        before = [state["results"][f"baseline-{seed}"] for seed in spec["seeds"]]
        after = [state["results"][f"trained-{seed}"] for seed in spec["seeds"]]
        comparison = compare_evaluations(before, after)
        heldout = state["results"]["train"].get("heldout_loss")
        if heldout is None and YAML(typ="safe").load(state["training_config"]).get(
            "eval_strategy", "no"
        ) != "no":
            raise ValueError(
                "training config evaluates a held-out split, but the run recorded no held-out loss"
            )
        comparison.update({
            "experiment_id": experiment_id,
            "run_id": state["results"]["train"]["run_id"],
            "heldout_loss": heldout,
        })
        state["comparison"] = comparison
        _save(root, state)
        sys.stdout.write(json.dumps(comparison, indent=2) + "\n")
        if comparison.get("schema") == "halo-comparison/v1":
            _publish_experiment_card(root, state)
