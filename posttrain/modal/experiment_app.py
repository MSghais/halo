"""Run and resume matched baseline, Halo training and checkpoint evaluation on Modal."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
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

from posttrain.experiments import compare_evaluations, load_eval_spec  # noqa: E402
from posttrain.launch import hub_repo_name  # noqa: E402
from posttrain.layout import POSTTRAIN_DIR, REPO_ROOT, checkout_relative, load_track  # noqa: E402
from posttrain.limits import parse_row_limit  # noqa: E402
from posttrain.modal import halo_app, release_app  # noqa: E402

app = modal.App("halo-competition-experiments")
app.include(halo_app.app)
app.include(release_app.app)
TRACK = load_track()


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
    for name in ("experiments.py", "launch.py", "layout.py", "limits.py"):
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
    (root / "evaluation-spec.yaml").write_text(_dump_yaml(state["eval_spec"]))
    provenance = {key: state[key] for key in (
        "experiment_id", "request", "source_commit", "source_dirty", "dataset_revision_policy"
    )}
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for key, result in state["results"].items():
        subject, separator, seed = key.partition("-")
        if subject in {"baseline", "trained"} and separator:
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


def _save(root: Path, state: dict) -> None:
    _write_artifacts(root, state)
    save_experiment.remote(state)


def _call(root: Path, state: dict, key: str, function, **kwargs) -> dict:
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
    state.pop("pending", None)
    _save(root, state)
    return result


def _score(root: Path, state: dict, subject: str, reuse_baseline: bool = True) -> list[dict]:
    spec = state["eval_spec"]
    training = YAML(typ="safe").load(state["training_config"])
    model = training["model_name_or_path"]
    revision = training["model_revision"]
    results = []
    for seed in spec["seeds"]:
        key = f"{subject}-{seed}"
        results.append(_call(
            root, state, key, release_app.evaluator_for(spec["tasks"]),
            model=model if subject == "baseline" else "",
            run_id=state["results"]["train"]["run_id"] if subject == "trained" else "",
            tasks=",".join(spec["tasks"]), seed=seed,
            label=f"{state['experiment_id']}-{key}",
            limit=spec["limit"], num_fewshot=spec["num_fewshot"],
            batch_size=spec["batch_size"], apply_chat_template=spec["apply_chat_template"],
            base_model=model, model_revision=revision, tokenizer=model, tokenizer_revision=revision,
            **({"reuse_baseline": reuse_baseline} if subject == "baseline" else {}),
        ))
    return results


_FRENCH_DOMAINS = {
    "insurance", "banking", "health_docs", "admin", "utilities", "fr_regulated", "language",
}


def _publish_experiment_card(root: Path, state: dict) -> None:
    """Write the matched base/tuned card and upload it with the checkpoint when Hub push is on."""
    from posttrain.scripts.build_model_card import write_card_artifacts  # noqa: PLC0415 — jinja2 and huggingface_hub are the hub group

    train = state["results"]["train"]
    (root / "meta.json").write_text(json.dumps(train, indent=2) + "\n")
    settings = halo_app._push_settings()
    repo_name = settings["repo"] or hub_repo_name(train)
    context = release_app.remote_card_context.remote(train["run_id"], repo_name)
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


@app.local_entrypoint()
def run(
    config: str,
    eval_spec: str,
    max_steps: int = 10,
    method: str = "sft",
    stage: str = "all",
    resume: str = "",
    retry_failed: bool = False,
    report_to_none: bool = False,
    trackio: bool = True,
    trackio_run: str = "stable",
    rerun_baseline: bool = False,
    train_limit: str = "",
    heldout_limit: str = "",
    eval_limit: str = "",
) -> None:
    """Stages: baseline, train, evaluate, compare, or all. Resume by experiment id.

    The baseline of a pinned base model is read from the runs volume when an earlier run
    evaluated it with the same settings and evaluator; ``--rerun-baseline`` evaluates it again.

    The training stage logs to a per-run Trackio SQLite. ``--no-trackio`` leaves the
    recipe's ``report_to`` (``none`` once frozen). ``--report-to-none`` does the same
    and wins. The frozen config stays ``report_to: none``; the launcher writes the
    Trackio copy. ``--trackio-run stable`` (default) overwrites the arm name; ``unique``
    keeps a stamped Trackio run.
    """
    from posttrain.launch import TRACKIO_RUN_MODES

    if stage not in {"all", "baseline", "train", "evaluate", "compare"}:
        raise ValueError("stage must be all, baseline, train, evaluate or compare")
    if max_steps < 0:
        raise ValueError("max_steps must be nonnegative; 0 uses the recipe budget")
    if trackio_run not in TRACKIO_RUN_MODES:
        raise ValueError(f"trackio_run must be one of {TRACKIO_RUN_MODES}")
    for limit in (train_limit, heldout_limit, eval_limit):
        if limit:
            parse_row_limit(limit)
    if retry_failed and not resume:
        raise ValueError("retry_failed requires --resume")
    trackio = trackio and not report_to_none
    report_to_none = not trackio
    config_path = TRACK.config_path(config)
    spec_path = Path(eval_spec)
    if not spec_path.is_file():
        spec_path = REPO_ROOT / eval_spec
    spec = load_eval_spec(spec_path)
    if eval_limit:
        spec["limit"] = parse_row_limit(eval_limit)
    original = config_path.read_text()
    request = {
        "config": checkout_relative(config_path), "config_text": original,
        "eval_spec": spec, "max_steps": max_steps, "method": method,
        "track": TRACK.name, "image": TRACK.halo_image, "source_digest": _source_digest(),
        "trackio": trackio,
        "train_limit": train_limit,
        "heldout_limit": heldout_limit,
    }
    if resume and not re.fullmatch(r"[a-zA-Z0-9._-]+", resume):
        raise ValueError("resume must be an experiment id")
    experiment_id = resume or f"{TRACK.name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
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
        training = YAML(typ="safe").load(original)
        model = training.get("model_name_or_path")
        if not isinstance(model, str) or not model:
            raise ValueError("training config must name a Hub model")
        if training.get("eval_strategy", "no") != "no" and not training.get("eval_on_start"):
            raise ValueError("a held-out eval needs eval_on_start: true, so step 0 scores the base model")
        training["model_revision"] = resolve_model_revision.remote(model, training.get("model_revision") or "main")
        training["seed"] = training.get("seed", 42)
        training["report_to"] = "none"
        if max_steps:
            training["max_steps"] = max_steps
        frozen = _dump_yaml(training)
        sys.stdout.write(
            halo_app.remote_parse_config.remote(method, request["config"], trackio, frozen) + "\n"
        )
        state = {
            "schema": "halo-experiment/v1", "experiment_id": experiment_id,
            "request": request, "eval_spec": spec, "training_config": frozen,
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
            "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()),
            "results": {}, "claim": False,
            "dataset_revision_policy": "Dataset references are preserved from the recipe; unpinned references remain unpinned.",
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
        _call(root, state, "train", halo_app.remote_launch,
              method=method, config=request["config"], arm=experiment_id,
              config_text=state["training_config"], report_to_none=report_to_none, trackio=trackio,
              trackio_run=trackio_run, push_settings={"push": False}, max_steps=0,
              train_limit=train_limit, heldout_limit=heldout_limit)
    if stage in {"all", "evaluate"}:
        if "train" not in state["results"]:
            raise ValueError("complete training before checkpoint evaluation")
        _score(root, state, "trained")
    if stage in {"all", "compare"}:
        if any(f"{subject}-{seed}" not in state["results"]
               for subject in ("baseline", "trained") for seed in spec["seeds"]):
            raise ValueError("complete all baseline and trained evaluations before comparing")
        before = [state["results"][f"baseline-{seed}"] for seed in spec["seeds"]]
        after = [state["results"][f"trained-{seed}"] for seed in spec["seeds"]]
        comparison = compare_evaluations(before, after)
        heldout = state["results"]["train"].get("heldout_loss")
        if heldout is None and YAML(typ="safe").load(state["training_config"]).get("eval_strategy", "no") != "no":
            raise ValueError("training config evaluates a held-out split, but the run recorded no held-out loss")
        comparison.update({"experiment_id": experiment_id, "run_id": state["results"]["train"]["run_id"],
                           "heldout_loss": heldout})
        state["comparison"] = comparison
        _save(root, state)
        sys.stdout.write(json.dumps(comparison, indent=2) + "\n")
        if comparison.get("schema") == "halo-comparison/v1":
            _publish_experiment_card(root, state)
