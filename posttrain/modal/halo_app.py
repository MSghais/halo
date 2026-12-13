"""Modal wrapper around the Halo image for post-training track runs.

Halo training is `halo launch <method> <config.yaml>` inside White Circle's image. This
app mounts `posttrain/` at `/workspace/posttrain` and runs from `/workspace`, so the
checkout-relative paths in a YAML (`posttrain/tracks/<track>/configs/...`) resolve as in
a local Halo container. The track ($POSTTRAIN_TRACK, else the only one under
`tracks/`) picks the Halo image and GPU from its `track.yaml`. Outputs go under `/runs`
on a Modal Volume.

From repo root:

    modal run posttrain/modal/halo_app.py::list_methods
    modal run posttrain/modal/halo_app.py::parse_config --method sft --config path_smoke_gemma4_lora.yaml
    modal run posttrain/modal/halo_app.py::dry_run --method sft --config path_smoke_gemma4_lora.yaml
    POSTTRAIN_TRACK=mistral modal run posttrain/modal/halo_app.py::launch \
        --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10

A run's arm is its config stem, plus `__<variant>` when `--overrides` change the recipe
(`--variant` is then required); its run id is `<arm>@<UTC stamp>`. Each run logs to a
Trackio SQLite under `/runs/<run id>/trackio` (project = the track id, run = the run id)
unless `--no-trackio` or `--report-to-none`. After the run, domain keys are stamped and
the run is copied into `/runs/trackio` so Group-by domain covers every Halo launch.

`--config` is relative to the track's configs/ (e.g. generated/<stem>.yaml) or
checkout-relative. A successful ::launch pushes the model to a PRIVATE Hugging Face
repo. Local env vars:

    HALO_HF_PUSH=0                 skip the push after launch (default 1)
    HALO_HF_NAMESPACE=<org>        owner of the repo (default: the token's user)
    HALO_HF_REPO=<owner>/<name>    exact repo (default: <namespace>/<student>-<domain>,
                                   or halo-<run id> when those are missing)
    HALO_HF_PUBLIC=1               create the repo public (default 0)

Runs the Halo the image holds, not the checkout's halo/. Training stdout/stderr is the
function's own stdout (terminal, ``modal app logs``, Modal Logs tab) and the same bytes
under ``/runs/<run id>/run.log``. Logs / meta.json under /runs are not claims.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import modal
from ruamel.yaml import YAML

# Locally the repo root; in the container (this file at /root) "/", harmless: there
# posttrain/ is importable from the image's PYTHONPATH=/workspace.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from posttrain.experiments import heldout_loss  # noqa: E402
from posttrain.launch import (  # noqa: E402
    RUNS_REMOTE,
    SHARED_TRACKIO_DIR,
    TRACKIO_RUN_MODES,
    build_halo_argv,
    filesystem_run_id,
    hub_repo_name,
    publish_trackio_run,
    resolve_arm,
    run_logged,
    trackio_run_name,
    write_trackio_config,
)
from posttrain.layout import (  # noqa: E402
    CONTAINER_MOUNT_IGNORE,
    CONTAINER_REPO_ROOT,
    GPUS_ENV,
    POSTTRAIN_DIR,
    REPO_ROOT,
    TRACK_ENV,
    checkout_relative,
    load_track,
    run_config_path,
    split_files,
    training_files,
)
from posttrain.limits import parse_row_limit  # noqa: E402
from posttrain.lora_sweep import validate_sweep  # noqa: E402
from posttrain.merge_checkpoint import find_model_dir, merge_or_copy_checkpoint  # noqa: E402
from posttrain.scripts.sync_trackio import refresh_local  # noqa: E402
from posttrain.tracking import volume_snapshot  # noqa: E402

TRACK = load_track(student=os.environ.get("POSTTRAIN_STUDENT"), gpus=int(os.environ.get(GPUS_ENV, "1")))

APP_NAME = "halo-competition"
HF_CACHE_PATH = "/root/.cache/huggingface"
RUNS_PATH = RUNS_REMOTE

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("halo-competition-runs", create_if_missing=True)

# Start without clearing the NGC entrypoint (Halo #223 maintainer: it already execs args).
# If a run exits after the banner only, switch to .entrypoint([]).
# Trackio is not in the Halo image; Transformers 5.24 TrackioCallback needs it.
mount_configs = os.environ.get("POSTTRAIN_MOUNT_CONFIGS")
image = (
    modal.Image.from_registry(TRACK.halo_image)
    .pip_install("trackio>=0.21.1,<1")
    .env(
        {
            "HF_HOME": HF_CACHE_PATH,
            "HUGGINGFACE_HUB_CACHE": f"{HF_CACHE_PATH}/hub",
            "TRANSFORMERS_CACHE": f"{HF_CACHE_PATH}/transformers",
            "HF_DATASETS_CACHE": f"{HF_CACHE_PATH}/datasets",
            TRACK_ENV: TRACK.name,
            "POSTTRAIN_STUDENT": os.environ.get("POSTTRAIN_STUDENT", ""),
            GPUS_ENV: str(TRACK.gpus),
        }
    )
    .add_local_dir(
        str(POSTTRAIN_DIR),
        remote_path=f"{CONTAINER_REPO_ROOT}/posttrain",
        ignore=(*CONTAINER_MOUNT_IGNORE, "datasets/out") if mount_configs else CONTAINER_MOUNT_IGNORE,
    )
)

if mount_configs:
    for local_path in training_files(TRACK, mount_configs):
        image = image.add_local_file(str(local_path), remote_path=f"{CONTAINER_REPO_ROOT}/{checkout_relative(local_path)}")

# The image mounts posttrain/ on PYTHONPATH. Only a file-based CLI entrypoint
# needs Modal's source mount, otherwise each function walks the entire package.
app = modal.App(APP_NAME, image=image, include_source=not __package__)

_hf_secret = modal.Secret.from_name("huggingface")


def _require_config(config: str) -> str:
    """Checkout-relative path of a track config; works locally and in the container."""
    return checkout_relative(TRACK.config_path(config))


def _sidecar_meta(config: str) -> dict:
    """Load the compose_config.py sidecar beside a checkout-relative YAML, if present."""
    meta_path = (REPO_ROOT / config).with_suffix(".meta.json")
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _data_source(sidecar: dict) -> str | None:
    """Hub repo suffix telling synth-only, traces-only, HF + synth and HF + trace runs apart;
    None for a catalog-only run."""
    if sidecar.get("data") in ("synth", "traces"):
        return f"{sidecar['data']}-only"
    mix = sidecar.get("synth_mix")
    source = f"hf-synth-{mix}" if mix and mix != "none" else None
    if sidecar.get("traces_mix", "none") != "none":
        source = f"{source}-traces" if source else "hf-traces"
    return source


def _parse_overrides(overrides: str | None) -> list[str]:
    if not overrides:
        return []
    return shlex.split(overrides)


def _arm(config_rel: str, variant: str, overrides: str) -> str:
    stem = _sidecar_meta(config_rel).get("stem") or Path(config_rel).stem
    return resolve_arm(stem, variant, _parse_overrides(overrides))


def _write_meta(run_dir: Path, payload: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "meta.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# Never uploaded: optimizer / RNG state, and anything that might hold a token.
# Keep in step with release_app._SKIP_UPLOAD.
_SKIP_UPLOAD = ("optimizer.pt", "scheduler.pt", "rng_state", ".env", "run.log")


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be 0 or 1, got {raw!r}")


def _push_settings() -> dict:
    """Read HALO_HF_* on the local side; the container does not inherit local env."""
    return {
        "push": _env_flag("HALO_HF_PUSH", True),
        "repo": os.environ.get("HALO_HF_REPO", "").strip(),
        "namespace": os.environ.get("HALO_HF_NAMESPACE", "").strip(),
        "public": _env_flag("HALO_HF_PUBLIC", False),
    }


def _repo_name(meta: dict, *, config: dict | None = None, stages: list[dict] | None = None) -> str:
    """Default Hub repo slug including method and adapter when known."""
    return hub_repo_name(meta, config=config, stages=stages)


def _read_heldout_loss(output: Path) -> dict | None:
    """Held-out loss from the newest ``trainer_state.json`` under output/; None when the run saved none."""
    states = sorted(
        output.glob("checkpoint-*/trainer_state.json"),
        key=lambda p: int(p.parent.name.split("-")[-1]) if p.parent.name.split("-")[-1].isdigit() else -1,
    )
    if (output / "trainer_state.json").is_file():
        states.append(output / "trainer_state.json")
    if not states:
        return None
    state = json.loads(states[-1].read_text(encoding="utf-8"))
    return heldout_loss(state.get("log_history") or [], state.get("global_step"))


def _frozen_config(run_dir: Path, meta: dict) -> dict:
    """Training YAML from the run snapshot when present."""
    snapshot = run_dir / "training-config.yaml"
    if not snapshot.is_file() and meta.get("config_snapshot"):
        snapshot = Path(meta["config_snapshot"])
    if snapshot.is_file():
        loaded = YAML(typ="safe").load(snapshot.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    return {}


def _push_to_hub(run_dir: Path, meta: dict, settings: dict) -> dict:
    """Upload the model, config and run meta. Evaluation and the full card: release_app.py."""
    from huggingface_hub import HfApi

    model_dir = find_model_dir(run_dir / "output")
    api = HfApi()
    repo_id = settings["repo"]
    if not repo_id:
        owner = settings["namespace"] or api.whoami()["name"]
        repo_id = f"{owner}/{_repo_name(meta, config=_frozen_config(run_dir, meta))}"
    private = not settings["public"]
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    # create_repo(exist_ok=True) leaves an existing repo's visibility as it was.
    if private and not api.repo_info(repo_id, repo_type="model").private:
        raise RuntimeError(f"{repo_id} is already public; set HALO_HF_PUBLIC=1 to push there")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for p in model_dir.iterdir():
            if p.is_file() and not any(s in p.name for s in _SKIP_UPLOAD):
                shutil.copy2(p, stage / p.name)
        (stage / "README.md").write_text(
            "---\ntags:\n- halo\n---\n\n"
            f"# Halo run {meta['run_id']}\n\n"
            "Automatic upload after training. Not evaluated; not a claim.\n",
            encoding="utf-8",
        )
        prov = stage / "halo"
        prov.mkdir()
        (prov / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        cfg = Path(meta["config_snapshot"]) if meta.get("config_snapshot") else run_config_path(meta)
        if cfg.is_file():
            shutil.copy2(cfg, prov / "config.yaml")
        api.upload_folder(
            repo_id=repo_id, folder_path=str(stage), commit_message=f"Halo run {meta['run_id']}"
        )
    return {"status": "pushed", "repo_id": repo_id, "url": f"https://huggingface.co/{repo_id}"}


@app.function(
    cpu=8,
    memory=96 * 1024,
    timeout=2 * 60 * 60,
    volumes={HF_CACHE_PATH: hf_cache_vol, RUNS_PATH: runs_vol},
    secrets=[_hf_secret],
)
def remote_merge_checkpoint(run_id: str, base_revision: str | None = None) -> str:
    """Merge a run's adapter into bf16 (or return a full checkpoint) for the next stage."""
    if not re.fullmatch(r"[a-zA-Z0-9._@-]+", run_id):
        raise ValueError(f"invalid run_id: {run_id!r}")
    if base_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", base_revision):
        raise ValueError("base_revision must be a pinned Hub commit")
    runs_vol.reload()
    merged = merge_or_copy_checkpoint(Path(RUNS_PATH) / run_id, base_revision=base_revision)
    runs_vol.commit()
    return str(merged)


@app.function(
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={HF_CACHE_PATH: hf_cache_vol},
)
def remote_list_methods() -> str:
    proc = subprocess.run(
        ["halo", "launch", "--list"],
        check=False,
        capture_output=True,
        text=True,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(f"halo launch --list failed ({proc.returncode}):\n{out}")
    return out


@app.function(
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={
        HF_CACHE_PATH: hf_cache_vol,
        RUNS_PATH: runs_vol,
    },
)
def remote_dry_run(
    method: str,
    config: str,
    nproc: int = 1,
    overrides: str = "",
) -> str:
    config_rel = _require_config(config)
    run_dir = f"{RUNS_PATH}/dry_run_{Path(config_rel).stem}"
    cmd = build_halo_argv(
        method,
        config_rel,
        dry_run=True,
        nproc=nproc,
        output_dir=run_dir,
        report_to_none=True,
        overrides=_parse_overrides(overrides),
    )
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, cwd=REPO_ROOT)
    out = (proc.stdout or "") + (proc.stderr or "")
    header = f"$ {' '.join(shlex.quote(c) for c in cmd)}\n"
    if proc.returncode != 0:
        raise RuntimeError(header + f"dry_run failed ({proc.returncode}):\n{out}")
    # Halo 1.3.0: --dry_run prints the launch argv; it does not call HaloArgumentParser
    # on the training YAML (that happens inside scripts/training/*.py via parse_script_args,
    # which also init_distributed). Use ::parse_config for unknown-key / boolean checks.
    note = (
        "\n[workshop note] halo launch --dry_run does not parse the training YAML. "
        "Run modal …::parse_config for HaloArgumentParser validation (CPU, no GPU).\n"
    )
    return header + out + note


def _halo_parser_dataclasses(method: str):
    """Return the dataclass tuple Halo's training script would parse for ``method``."""
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.script_arguments import ModelArguments

    if method in ("sft",):
        from trl import SFTConfig

        from halo.configs.sft import SFTScriptArguments

        return (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
    if method in ("teacher-distill", "teacher_distill", "distill"):
        from halo.configs.distillation import TeacherDistillationConfig, TeacherDistillScriptArguments

        return (
            TeacherDistillScriptArguments,
            TeacherDistillationConfig,
            ModelArguments,
            ParallelismArguments,
        )
    if method in ("dpo", "preference/dpo"):
        from trl import DPOConfig

        from halo.configs.preference import DPOScriptArguments

        return (DPOScriptArguments, DPOConfig, ModelArguments, ParallelismArguments)
    if method in ("kto", "preference/kto"):
        from trl import KTOConfig

        from halo.configs.preference import KTOScriptArguments

        return (KTOScriptArguments, KTOConfig, ModelArguments, ParallelismArguments)
    if method in ("grpo/offline", "offline"):
        from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments

        return (
            OfflineGRPOScriptArguments,
            OfflineGRPOConfig,
            ModelArguments,
            ParallelismArguments,
        )
    raise ValueError(
        f"parse_config supports sft, teacher-distill, dpo, kto, and grpo/offline only "
        f"(got {method!r}). Extend _halo_parser_dataclasses when adding methods."
    )


def _split_cache_dir(source, method, test_size, ratio, fields, seed, limits) -> Path | None:
    # Only immutable local inputs are safe to reuse. A Hub name can change between runs.
    paths = [source] if isinstance(source, str) else source
    if isinstance(paths, list) and paths and all(
        isinstance(path, str) and path.endswith(".jsonl") and Path(path).is_file() for path in paths
    ):
        hashes = []
        for path in paths:
            with Path(path).open("rb") as stream:
                hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
        inputs = [1, TRACK.halo_image, method, source, hashes, test_size, ratio, fields, seed, limits]
        key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        return Path(RUNS_PATH) / "dataset-splits" / key
    return None


def _tokenization_cache(snapshot: Path, selection: dict | None) -> str | None:
    """Namespace Halo's Arrow map cache by frozen split, image and pinned tokenizer."""
    if not selection or selection["cache"] == "uncached":
        return None
    recipe = YAML(typ="safe").load(snapshot)
    revision = recipe.get("model_revision")
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        return None
    identity = [
        TRACK.halo_image, selection["path"], recipe["model_name_or_path"], revision,
        recipe.get("tokenizer_subfolder"), recipe.get("max_length"), recipe.get("chat_template"),
    ]
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return f"{HF_CACHE_PATH}/datasets/halo-maps/{digest}"


def _schedule_cyber_loss(snapshot: Path, max_steps: int, overrides: str | None) -> None:
    """Align the fixed validation schedule with the effective training budget."""
    recipe = YAML(typ="safe").load(snapshot)
    if any(str(path).startswith("posttrain/datasets/out/cyber_mix_") for path in recipe.get("dataset", [])) and (
        recipe.get("test_size") is None
    ):
        steps = max_steps or recipe.get("max_steps", 0)
        for override in _parse_overrides(overrides):
            key, _, value = override.lstrip("-").partition("=")
            if key in {"dataset", "test_size", "dataset_ratio", "eval_strategy", "eval_steps", "eval_on_start"}:
                raise ValueError(f"Cannot override {key} for a fixed cyber holdout")
            if key == "max_steps":
                steps = int(value)
        if steps > 0:
            # At most four intervals, with the final update always evaluated.
            intervals = max(n for n in range(1, 5) if steps % n == 0)
            recipe.update(eval_strategy="steps", eval_steps=steps // intervals, eval_on_start=True)
            YAML().dump(recipe, snapshot)


def _hold_out_catalog_only(snapshot: Path, run_dir: Path, method: str, synth_dataset: str) -> dict:
    """Fix the catalog sources' train/test split and load ``synth_dataset`` as a train-only source.

    The snapshot then lists the fixed catalog split and the synth JSONL with ``test_size: null``,
    so Halo trains on both and measures held-out loss on catalog rows only.
    """
    from halo.data.sources.loading import load_datasets_auto  # noqa: PLC0415 — supplied by the Halo image

    yaml = YAML()
    values = yaml.load(snapshot)
    sources = [values["dataset"]] if isinstance(values["dataset"], str) else list(values["dataset"])
    if synth_dataset not in sources:
        raise ValueError(f"synth-mix train: {synth_dataset} is not in the recipe dataset {sources}")
    catalog = [source for source in sources if source != synth_dataset]
    test_size = values.get("test_size")
    if not catalog or test_size is None or not 0 < test_size < 1:
        raise ValueError("synth-mix train needs catalog sources and 0 < test_size < 1 in the recipe")
    if values.get("dataset_ratio") is not None:
        raise ValueError("synth-mix train does not support dataset_ratio; unset it in the recipe")
    args_class = _halo_parser_dataclasses(method)[0]
    fields = {
        "conversation_field": values.get("conversation_field", getattr(args_class, "conversation_field", None)),
        "template_columns": {
            key: values.get(key, getattr(args_class, key, None))
            for key in ("tools_field", "reasoning_effort_field")
        },
    }
    os.chdir(REPO_ROOT)
    datasets, preprocessed = load_datasets_auto(
        catalog if len(catalog) > 1 else catalog[0], test_size, None, seed=values.get("seed", 42), **fields
    )
    if preprocessed:
        raise ValueError("synth-mix train needs raw catalog datasets, not a tokenized one")
    destination = run_dir / "catalog-split"
    datasets.save_to_disk(str(destination))
    values["dataset"] = [str(destination), synth_dataset]
    values["test_size"] = None
    yaml.dump(values, snapshot)
    split = {name: len(datasets[name]) for name in ("train", "test")}
    print(f"synth-mix train: catalog split {split}; {synth_dataset} trains only")
    return {"catalog": catalog, "catalog_split": split, "synth_train_only": synth_dataset}


def _materialize_row_limits(
    snapshot: Path, run_dir: Path | None, method: str, train_limit: str, heldout_limit: str,
    fixed_split: bool = False,
) -> dict | None:
    """Warm capped local splits on CPU when run_dir is None, or bind them to a training snapshot."""
    if not train_limit and not heldout_limit:
        return None
    from halo.data.sources.loading import load_datasets_auto  # noqa: PLC0415 — supplied by the Halo image

    started = time.monotonic()
    limits = {
        "train": parse_row_limit(train_limit) if train_limit else 0,
        "test": parse_row_limit(heldout_limit) if heldout_limit else 0,
    }
    yaml = YAML()
    values = yaml.load(snapshot)
    args_class = _halo_parser_dataclasses(method)[0]
    source = values["dataset"]
    test_size = values.get("test_size", getattr(args_class, "test_size", None))
    paths = [source] if isinstance(source, str) else source
    if len(paths) == 1 and (REPO_ROOT / paths[0] / "dataset_dict.json").is_file():
        split_files(REPO_ROOT / paths[0])
        if test_size is not None:
            raise ValueError("A fixed held-out split requires test_size: null")
    elif fixed_split:
        if test_size is not None:
            raise ValueError("A fixed held-out split requires test_size: null")
    elif test_size is None or not 0 < test_size < 1:
        raise ValueError("row limits require 0 < test_size < 1 in the recipe to create a disjoint held-out split")
    os.chdir(REPO_ROOT)
    ratio = values.get("dataset_ratio", getattr(args_class, "dataset_ratio", None))
    fields = {
        "conversation_field": values.get("conversation_field", getattr(args_class, "conversation_field", None)),
        "template_columns": {
            key: values.get(key, getattr(args_class, key, None))
            for key in ("tools_field", "reasoning_effort_field")
        },
    }
    seed = values.get("seed", 42)
    cache = _split_cache_dir(source, method, test_size, ratio, fields, seed, limits)
    if cache is None and run_dir is None:
        return None

    manifest = cache / "ready.json" if cache else None
    hit = manifest is not None and manifest.is_file()
    if hit:
        selection = json.loads(manifest.read_text())
        if not (Path(selection["path"]) / "dataset_dict.json").is_file():
            raise FileNotFoundError(f"Incomplete cached dataset at {selection['path']}")
    else:
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            # Concurrent builders write distinct datasets. Publish only after all shards are visible.
            destination = Path(tempfile.mkdtemp(dir=cache))
        else:
            destination = run_dir / "dataset"
        datasets, preprocessed = load_datasets_auto(source, test_size, ratio, **fields)
        if preprocessed:
            raise ValueError("row limits require raw datasets; subset before preprocessing a tokenized dataset")
        before = {split: len(datasets[split]) for split in limits}
        for split, limit in limits.items():
            if limit and limit < len(datasets[split]):
                datasets[split] = datasets[split].shuffle(seed=seed).select(range(limit))
        datasets.save_to_disk(str(destination))
        selection = {
            "available": before, "selected": {split: len(datasets[split]) for split in limits},
            "path": str(destination),
        }
        if manifest:
            runs_vol.commit()
            temporary = destination.with_suffix(".json")
            temporary.write_text(json.dumps(selection))
            temporary.replace(manifest)
            runs_vol.commit()
    status = "hit" if hit else "miss" if cache else "uncached"
    elapsed = time.monotonic() - started
    print(f"Dataset split cache {status} in {elapsed:.2f}s: {selection['path']}")
    if run_dir is not None:
        values["dataset"] = selection["path"]
        values["test_size"] = None
        values["dataset_ratio"] = None
        yaml.dump(values, snapshot)
    return {
        "source": source, "requested": {"train": train_limit or "full", "test": heldout_limit or "full"},
        **selection, "cache": status, "seconds": elapsed,
    }


@app.function(
    cpu=2,
    memory=8192,
    timeout=600,
    volumes={
        HF_CACHE_PATH: hf_cache_vol,
        RUNS_PATH: runs_vol,
    },
)
def remote_parse_config(
    method: str, config: str, trackio: bool = True, config_text: str = "",
    train_limit: str = "", heldout_limit: str = "",
) -> str:
    """Call Halo's HaloArgumentParser on the YAML (its Trackio copy with ``trackio``). CPU only."""
    from halo.configs.parser import HaloArgumentParser

    for limit in (train_limit, heldout_limit):
        if limit:
            parse_row_limit(limit)
    config_remote = _require_config(config)
    os.chdir(REPO_ROOT)
    if config_text:
        supplied = Path(tempfile.mkdtemp()) / "training-config.yaml"
        supplied.write_text(config_text, encoding="utf-8")
        config_remote = str(supplied)
    if trackio:
        copy = Path(tempfile.mkdtemp()) / "config.trackio.yaml"
        write_trackio_config(
            Path(config_remote) if Path(config_remote).is_absolute() else REPO_ROOT / config_remote,
            copy, project=TRACK.track_id, run_name="parse-config-check"
        )
        config_remote = str(copy)
    dataclasses = _halo_parser_dataclasses(method)
    parser = HaloArgumentParser(dataclasses)
    # Modal CPU workers have no GPU; TrainingArguments.__post_init__ refuses bf16
    # without use_cpu. Inject for key validation only — does not change launch YAMLs.
    try:
        # Same reader as Halo's parser (ruamel, YAML 1.2), so values match a real launch.
        values = YAML(typ="safe").load(Path(config_remote))
        if not isinstance(values, dict):
            raise ValueError(f"YAML root must be a mapping: {config_remote}")
        values = {**values, "use_cpu": True}
        parsed = parser.parse_dict(values, allow_extra_keys=False)
    except Exception as exc:
        raise RuntimeError(
            f"HaloArgumentParser FAILED for method={method!r} config={config_remote}:\n{exc}"
        ) from exc
    if config_text and (train_limit or heldout_limit):
        runs_vol.reload()
        _materialize_row_limits(Path(config_remote), None, method, train_limit, heldout_limit)
    objs = list(parsed if isinstance(parsed, (list, tuple)) else [parsed])
    kinds = [type(obj).__name__ for obj in objs]
    tracking = []
    for obj in objs:
        for key in (
            "report_to", "project", "run_name", "trackio_static_space_id", "enable_efficiency_metrics"
        ):
            if hasattr(obj, key):
                tracking.append(f"{type(obj).__name__}.{key}={getattr(obj, key)!r}")
    return (
        f"PASS HaloArgumentParser method={method!r} config={config_remote}\n"
        f"parsed dataclasses: {kinds}\n"
        f"tracking fields: {tracking}\n"
    )


@app.function(
    gpu=TRACK.modal_gpu,
    cpu=8,
    memory=TRACK.memory,
    timeout=6 * 60 * 60,
    volumes={
        HF_CACHE_PATH: hf_cache_vol,
        RUNS_PATH: runs_vol,
    },
    secrets=[_hf_secret],
)
def remote_launch(
    method: str,
    config: str,
    arm: str,
    nproc: int = 1,
    max_steps: int = 0,
    overrides: str = "",
    variant: str = "",
    report_to_none: bool = False,
    trackio: bool = False,
    trackio_run: str = "unique",
    push_settings: dict | None = None,
    config_text: str = "",
    train_limit: str = "",
    heldout_limit: str = "",
    sweep_lrs: str = "",
) -> dict:
    if nproc != TRACK.gpus:
        raise ValueError(
            f"nproc={nproc} but the container holds {TRACK.gpus} GPU(s): "
            f"deploy with {GPUS_ENV}={nproc} (modal-commands.sh --gpus {nproc})"
        )
    config_rel = _require_config(config)
    runs_vol.reload()
    if train_limit or heldout_limit:
        for override in _parse_overrides(overrides):
            if override.lstrip("-").split("=", 1)[0] in {"dataset", "test_size", "dataset_ratio", "seed"}:
                raise ValueError("dataset and seed overrides cannot accompany row limits; set them in the recipe")
    if trackio_run not in TRACKIO_RUN_MODES:
        raise ValueError(f"trackio_run must be one of {TRACKIO_RUN_MODES}, got {trackio_run!r}")

    rid = filesystem_run_id(arm)
    trackio_name = trackio_run_name(arm, mode=trackio_run, run_id=rid)
    run_dir = Path(RUNS_PATH) / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"

    snapshot = run_dir / "training-config.yaml"
    snapshot.write_text(config_text or (REPO_ROOT / config_rel).read_text(), encoding="utf-8")
    _schedule_cyber_loss(snapshot, max_steps, overrides)
    if sweep_lrs:
        from huggingface_hub import HfApi

        recipe = YAML(typ="safe").load(snapshot)
        validate_sweep(recipe, sweep_lrs, method, nproc, overrides)
        if trackio or (push_settings and push_settings["push"]):
            raise ValueError("sweeps require --no-hf-push and --report-to-none")
        recipe["model_revision"] = HfApi().model_info(
            recipe["model_name_or_path"], revision=recipe.get("model_revision") or "main"
        ).sha
        if not re.fullmatch(r"[0-9a-f]{40}", recipe["model_revision"] or ""):
            raise ValueError("sweep requires a pinned Hub model")
        YAML().dump(recipe, snapshot)
    sidecar = _sidecar_meta(config_rel)
    synth_mix = None
    if sidecar.get("synth_mix") == "train":
        synth_mix = _hold_out_catalog_only(snapshot, run_dir, method, sidecar["synth_dataset"])
    data_selection = _materialize_row_limits(
        snapshot, run_dir, method, train_limit, heldout_limit, fixed_split=synth_mix is not None
    )
    launched_config = str(snapshot)
    env = dict(os.environ)
    token_cache = _tokenization_cache(snapshot, data_selection) if method == "sft" and not overrides else None
    if token_cache:
        hf_cache_vol.reload()
        env["HF_DATASETS_CACHE"] = token_cache
        print(f"Halo tokenization cache: {token_cache}")
    tracking = None
    if trackio:
        launched = run_dir / "config.trackio.yaml"
        write_trackio_config(snapshot, launched, project=TRACK.track_id, run_name=trackio_name)
        launched_config = str(launched)
        # One SQLite per run: parallel runs never commit over each other's database.
        env["TRACKIO_DIR"] = str(run_dir / "trackio")
        tracking = {
            "project": TRACK.track_id,
            "run": trackio_name,
            "filesystem_run_id": rid,
            "trackio_run": trackio_run,
            "dir": env["TRACKIO_DIR"],
        }

    cmd = build_halo_argv(
        method,
        launched_config,
        dry_run=False,
        nproc=nproc,
        output_dir=str(run_dir / "output"),
        report_to_none=report_to_none,
        max_steps=max_steps if max_steps > 0 else None,
        overrides=_parse_overrides(overrides),
    )

    if sweep_lrs:
        cmd = [sys.executable, "-m", "posttrain.lora_sweep", sweep_lrs, *cmd[3:]]
    meta = {
        "run_id": rid,
        "arm": arm,
        "variant": variant or None,
        "overrides": overrides or None,
        "track": TRACK.name,
        "track_id": TRACK.track_id,
        "method": method,
        "config": config_rel,
        "config_snapshot": str(snapshot),
        "data_selection": data_selection,
        "synth_mix": synth_mix or sidecar.get("synth_mix"),
        "data_source": _data_source(sidecar),
        "tokenization_cache": token_cache,
        "sweep_lrs": sweep_lrs or None,
        "launched_config": launched_config,
        "trackio": tracking,
        "trackio_run": trackio_run if trackio else None,
        "trackio_name": trackio_name if trackio else None,
        "halo_image": TRACK.halo_image,
        "nproc": nproc,
        "max_steps": max_steps if max_steps > 0 else None,
        "cmd": cmd,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "claim": False,
        "note": "Plumbing / path result only unless track README says otherwise.",
        "student_id": sidecar.get("student_id"),
        "teacher_id": sidecar.get("teacher_id"),
        "domain": sidecar.get("domain"),
        "eval_benchmarks": sidecar.get("eval_benchmarks"),
    }
    _write_meta(run_dir, meta)

    t0 = time.time()
    log_path.write_text(f"$ {' '.join(shlex.quote(c) for c in cmd)}\n\n", encoding="utf-8")
    exit_code = run_logged(cmd, log_path, cwd=REPO_ROOT, env=env)
    elapsed = time.time() - t0

    meta.update(
        {
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(elapsed, 2),
            "exit_code": exit_code,
            "log_path": str(log_path),
        }
    )
    _write_meta(run_dir, meta)
    # Persist run artifacts (Trackio SQLite included) and downloaded weights even on failure.
    runs_vol.commit()
    hf_cache_vol.commit()

    if exit_code != 0:
        tail = ""
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
            tail = text[-4000:]
        except OSError:
            pass
        raise RuntimeError(
            f"halo launch failed ({exit_code}); see {log_path}\n{tail}"
        )

    if trackio and tracking:
        try:
            with volume_snapshot(runs_vol, Path(SHARED_TRACKIO_DIR), TRACK.track_id) as scratch:
                published = publish_trackio_run(
                    run_dir / "trackio",
                    project=TRACK.track_id,
                    run_name=trackio_name,
                    config_updates={
                        "domain": sidecar.get("domain"),
                        "student": sidecar.get("student_id"),
                        "mode": method,
                        "arm": "train",
                        "source": "modal",
                        "training_run": rid,
                    },
                    shared_trackio_dir=scratch,
                )
                if published is None:
                    raise ValueError(f"No Trackio metrics for {trackio_name}")
            tracking.update(shared_dir=SHARED_TRACKIO_DIR, domain=sidecar.get("domain"))
        except Exception as exc:  # noqa: BLE001 — preserve the completed checkpoint
            meta["trackio_publish_error"] = f"{type(exc).__name__}: {exc}"
            sys.stderr.write(f"Trackio export failed for {rid}: {exc}\n")
    if sweep_lrs:
        meta["sweep_trials"] = json.loads((run_dir / "output" / "trials.json").read_text())
    else:
        meta["heldout_loss"] = _read_heldout_loss(run_dir / "output")
    if push_settings and push_settings["push"]:
        # A failed upload must not fail a finished training run; the model is on the volume.
        try:
            meta["hf_push"] = _push_to_hub(run_dir, meta, push_settings)
        except Exception as exc:
            meta["hf_push"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    else:
        meta["hf_push"] = {"status": "disabled"}
    _write_meta(run_dir, meta)
    runs_vol.commit()
    return meta


@app.local_entrypoint()
def list_methods() -> None:
    """Print Halo's `halo launch --list` catalog from the image."""
    print(remote_list_methods.remote())


@app.local_entrypoint()
def dry_run(
    method: str = "sft",
    config: str = "path_smoke_gemma4_lora.yaml",
    nproc: int = 1,
    overrides: str = "",
) -> None:
    """Print the command Halo would run (no training).

    Checked against Halo 1.3.0: ``halo launch --dry_run`` prints the container /
    torchrun argv and does **not** run ``HaloArgumentParser`` on the YAML.
    Unknown keys and YAML 1.1 booleans still need ``::parse_config``.
    """
    print(
        remote_dry_run.remote(
            method=method,
            config=config,
            nproc=nproc,
            overrides=overrides,
        )
    )
    print(
        "\nnote: dry_run does not parse the training YAML. "
        "Use ::parse_config for unknown-key / boolean checks (CPU, no GPU)."
    )


@app.local_entrypoint()
def parse_config(
    method: str = "sft",
    config: str = "path_smoke_gemma4_lora.yaml",
    trackio: bool = True,
    train_limit: str = "",
    heldout_limit: str = "",
) -> None:
    """CPU-only: call Halo's HaloArgumentParser on the Trackio copy ::launch runs, or the YAML itself with ``--no-trackio``."""
    print(remote_parse_config.remote(
        method=method, config=config, trackio=trackio, train_limit=train_limit, heldout_limit=heldout_limit,
    ))


@app.local_entrypoint()
def launch(
    method: str = "sft",
    config: str = "path_smoke_gemma4_lora.yaml",
    nproc: int = 1,
    max_steps: int = 10,
    overrides: str = "",
    variant: str = "",
    report_to_none: bool = False,
    trackio: bool = True,
    trackio_run: str = "unique",
    train_limit: str = "",
    heldout_limit: str = "",
    sweep_lrs: str = "",
) -> None:
    """Run `halo launch` on ``nproc`` GPUs of the track's type (one by default; set POSTTRAIN_GPUS to match). Default max_steps=10 for path checks.

    Logs to a per-run Trackio SQLite unless ``--no-trackio`` (YAML ``report_to`` stands) or
    ``--report-to-none`` (forces ``--report_to=none``, and wins over Trackio). Finished runs
    are stamped with ``domain`` and copied into ``/runs/trackio`` for Group-by domain.
    ``--trackio-run stable`` overwrites the Halo arm name in Trackio; ``unique`` (default)
    keeps a stamped name. ``--variant`` names the arm when ``--overrides`` change the recipe.
    """
    trackio = trackio and not report_to_none
    if trackio_run not in TRACKIO_RUN_MODES:
        raise SystemExit(f"--trackio-run must be one of {', '.join(TRACKIO_RUN_MODES)}")
    for limit in (train_limit, heldout_limit):
        if limit:
            parse_row_limit(limit)
    try:
        arm = _arm(_require_config(config), variant, overrides)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"arm: {arm}")
    if nproc != TRACK.gpus:
        raise SystemExit(f"--nproc {nproc} needs {GPUS_ENV}={nproc}; modal-commands.sh --gpus {nproc} sets both")
    if nproc > 1:
        print(f"warning: {nproc} GPUs on Modal is untested here; path-check with a few steps first.")
    push_settings = _push_settings()
    if sweep_lrs:
        validate_sweep(YAML(typ="safe").load(TRACK.config_path(config)), sweep_lrs, method, nproc, overrides)
        if push_settings["push"] or not report_to_none:
            raise ValueError("sweeps require --no-hf-push and --report-to-none")
    if push_settings["push"]:
        visibility = "PUBLIC" if push_settings["public"] else "private"
        print(f"after training: push to a {visibility} Hugging Face repo (HALO_HF_PUSH=0 to skip)")
    meta = remote_launch.remote(
        method=method,
        config=config,
        arm=arm,
        nproc=nproc,
        max_steps=max_steps,
        overrides=overrides,
        variant=variant,
        report_to_none=report_to_none,
        trackio=trackio,
        trackio_run=trackio_run,
        push_settings=push_settings,
        sweep_lrs=sweep_lrs,
        train_limit=train_limit,
        heldout_limit=heldout_limit,
    )
    print(json.dumps(meta, indent=2, sort_keys=True))
    if trackio and not meta.get("trackio_publish_error"):
        refresh_local(runs_vol, TRACK.track_id)
    if meta["hf_push"]["status"] == "failed":
        print(f"\nWARNING: training succeeded but the Hub push failed: {meta['hf_push']['error']}")
