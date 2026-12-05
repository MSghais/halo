"""Modal wrapper around the Halo ECR image for workshop Halo Competition runs.

Halo training is `halo launch <method> <config.yaml>` inside White Circle's image —
not an in-repo Python SDK. This app mounts
`configs/` at `/configs` and writes
outputs under `/runs` on a Modal Volume.

From repo root:

    modal run modal/halo_app.py::list_methods
    modal run modal/halo_app.py::parse_config --method sft --config path_smoke_gemma4_lora.yaml
    modal run modal/halo_app.py::dry_run --method sft --config path_smoke_gemma4_lora.yaml
    modal run modal/halo_app.py::launch --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10

A successful ::launch pushes the model to a PRIVATE Hugging Face repo. Local env vars:

    HALO_HF_PUSH=1                 push after launch (default 0 — path checks stay local)
    HALO_HF_NAMESPACE=<org>        owner of the repo (default: the token's user)
    HALO_HF_REPO=<owner>/<name>    exact repo (default: <namespace>/halo-<run id>)
    HALO_HF_PUBLIC=1               create the repo public (default 0)

Checkout-relative paths (`mistral-ft/configs/...`) are rewritten to `/configs/...`
inside the container before Halo reads the YAML.

Does not import labs/runners/modal or slm-tune. Logs / meta.json under /runs are not claims.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import modal

# Provisional pin until Track Rules publish (see resources/TRACK.md).
# Halo 1.3.0 (2026-12-01); Modal Image Builder ≥ 2025.06 preferred (human-docs/modal.md).
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

APP_NAME = "halo-competition"
HF_CACHE_PATH = "/root/.cache/huggingface"
RUNS_PATH = "/runs"
CONFIGS_REMOTE = "/configs"

_LOCAL_DIR = Path(__file__).resolve().parent
_WORKSHOP_DIR = _LOCAL_DIR.parent
_CONFIGS_LOCAL = _WORKSHOP_DIR / "configs"

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("halo-competition-runs", create_if_missing=True)

# Start without clearing the NGC entrypoint (Halo #223 maintainer: it already execs args).
# If a run exits after the banner only, switch to .entrypoint([]).
# Trackio is not in the Halo image; Transformers 5.24 TrackioCallback needs it.
# SQLite lands under HF_HOME/trackio on the hf-cache volume (Trackio default).
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .pip_install("trackio>=0.21.1,<1")
    .env(
        {
            "HF_HOME": HF_CACHE_PATH,
            "HUGGINGFACE_HUB_CACHE": f"{HF_CACHE_PATH}/hub",
            "TRANSFORMERS_CACHE": f"{HF_CACHE_PATH}/transformers",
            "HF_DATASETS_CACHE": f"{HF_CACHE_PATH}/datasets",
        }
    )
    .add_local_dir(str(_CONFIGS_LOCAL), remote_path=CONFIGS_REMOTE)
)

app = modal.App(APP_NAME, image=image)

_hf_secret = modal.Secret.from_name("huggingface")


def _resolve_config_name(config: str) -> str:
    """Return path relative to configs/ (posix). Supports generated/foo.yaml."""
    raw = Path(config)
    if raw.suffix not in {".yaml", ".yml"}:
        raw = raw.with_suffix(".yaml")
    # Nested under the mounted configs tree (e.g. generated/stem.yaml).
    if len(raw.parts) > 1:
        return raw.as_posix()
    return raw.name


def _config_remote_path(config: str) -> str:
    return f"{CONFIGS_REMOTE}/{_resolve_config_name(config)}"


_CHECKOUT_CONFIGS_PREFIX = "mistral-ft/configs/"


def _rewrite_checkout_path(value: str) -> str:
    """Map Halo-repo-root paths onto the Modal /configs mount."""
    if value.startswith(_CHECKOUT_CONFIGS_PREFIX):
        return f"{CONFIGS_REMOTE}/{value[len(_CHECKOUT_CONFIGS_PREFIX) :]}"
    return value


def _rewrite_config_values(node):
    """Rewrite checkout-relative strings in a loaded YAML tree."""
    if isinstance(node, dict):
        return {k: _rewrite_config_values(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_rewrite_config_values(v) for v in node]
    if isinstance(node, str):
        return _rewrite_checkout_path(node)
    return node


def _materialize_config_for_modal(config_remote: str) -> str:
    """Write a rewritten YAML next to the mounted file when checkout paths appear.

    Returns the path Halo should read (original or rewritten).
    """
    import yaml

    src = Path(config_remote)
    text = src.read_text(encoding="utf-8")
    if _CHECKOUT_CONFIGS_PREFIX not in text:
        return config_remote
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {config_remote}")
    rewritten = _rewrite_config_values(data)
    out = src.with_name(f"{src.stem}.modal{src.suffix}")
    out.write_text(
        "# Rewritten for Modal /configs mount — do not edit by hand.\n"
        + yaml.safe_dump(rewritten, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    return str(out)


def _sidecar_meta(config_name: str) -> dict:
    """Load compose_config.py sidecar if present beside the YAML under /configs."""
    rel = _resolve_config_name(config_name)
    meta_path = Path(CONFIGS_REMOTE) / Path(rel).with_suffix(".meta.json")
    if not meta_path.is_file():
        # Local path when inspecting outside the container (unit / dry helpers).
        local = _CONFIGS_LOCAL / Path(rel).with_suffix(".meta.json")
        if not local.is_file():
            return {}
        meta_path = local
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _build_halo_argv(
    method: str,
    config_remote: str,
    *,
    dry_run: bool = False,
    nproc: int = 1,
    output_dir: str | None = None,
    report_to_none: bool = False,
    max_steps: int | None = None,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    cmd: list[str] = ["halo", "launch"]
    if dry_run:
        cmd.append("--dry_run")
    cmd.append(method)
    cmd.append(config_remote)
    if nproc and nproc > 1:
        cmd.extend(["-n", str(nproc)])
    if output_dir:
        cmd.append(f"--output_dir={output_dir}")
    if report_to_none:
        cmd.append("--report_to=none")
    if max_steps is not None and max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    for item in extra_overrides:
        item = item.strip()
        if not item:
            continue
        cmd.append(item if item.startswith("--") else f"--{item}")
    return cmd


def _run_id(method: str, config_name: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = Path(config_name).stem
    return f"{stamp}_{method.replace('/', '-')}_{stem}"


def _write_meta(run_dir: Path, payload: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "meta.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _parse_overrides(overrides: str | None) -> list[str]:
    if not overrides:
        return []
    return shlex.split(overrides)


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
        "push": _env_flag("HALO_HF_PUSH", False),
        "repo": os.environ.get("HALO_HF_REPO", "").strip(),
        "namespace": os.environ.get("HALO_HF_NAMESPACE", "").strip(),
        "public": _env_flag("HALO_HF_PUBLIC", False),
    }


def _repo_name(run_id: str) -> str:
    """Hub-safe repo name (max 96 chars, no '--' or '..')."""
    name = re.sub(r"[^a-z0-9._-]+", "-", f"halo-{run_id}".lower())
    name = re.sub(r"([-.])[-.]+", r"\1", name)
    return name[:96].strip("-._")


def _find_model_dir(output: Path) -> Path:
    """Final save in output/, else the newest checkpoint-N/."""
    markers = ("adapter_config.json", "config.json")
    ckpts = sorted(
        (p for p in output.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()),
        key=lambda p: int(p.name.split("-")[-1]),
        reverse=True,
    )
    for d in [output, *ckpts]:
        if any((d / m).is_file() for m in markers):
            return d
    raise FileNotFoundError(f"no adapter_config.json / config.json under {output}")


def _push_to_hub(run_dir: Path, meta: dict, settings: dict) -> dict:
    """Upload the model, config and run meta. Evaluation and the full card: release_app.py."""
    from huggingface_hub import HfApi

    model_dir = _find_model_dir(run_dir / "output")
    api = HfApi()
    repo_id = settings["repo"]
    if not repo_id:
        owner = settings["namespace"] or api.whoami()["name"]
        repo_id = f"{owner}/{_repo_name(meta['run_id'])}"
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
        cfg = Path(meta["config_remote"])
        if cfg.is_file():
            shutil.copy2(cfg, prov / "config.yaml")
        api.upload_folder(
            repo_id=repo_id, folder_path=str(stage), commit_message=f"Halo run {meta['run_id']}"
        )
    return {"status": "pushed", "repo_id": repo_id, "url": f"https://huggingface.co/{repo_id}"}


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
    config_remote = _config_remote_path(config)
    if not Path(config_remote).is_file():
        raise FileNotFoundError(
            f"Config not mounted at {config_remote}. "
            f"Expected a file under configs/."
        )
    config_remote = _materialize_config_for_modal(config_remote)
    run_dir = f"{RUNS_PATH}/dry_run_{Path(config_remote).stem}"
    cmd = _build_halo_argv(
        method,
        config_remote,
        dry_run=True,
        nproc=nproc,
        output_dir=run_dir,
        report_to_none=True,
        extra_overrides=_parse_overrides(overrides),
    )
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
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
        from halo.configs.sft import SFTScriptArguments
        from trl import SFTConfig

        return (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
    if method in ("teacher-distill", "teacher_distill", "distill"):
        from halo.configs.distillation import TeacherDistillationConfig, TeacherDistillScriptArguments

        return (
            TeacherDistillScriptArguments,
            TeacherDistillationConfig,
            ModelArguments,
            ParallelismArguments,
        )
    raise ValueError(
        f"parse_config supports sft and teacher-distill only (got {method!r}). "
        "Extend _halo_parser_dataclasses when adding methods."
    )


@app.function(
    cpu=2,
    memory=8192,
    timeout=600,
    volumes={
        HF_CACHE_PATH: hf_cache_vol,
        RUNS_PATH: runs_vol,
    },
)
def remote_parse_config(method: str, config: str) -> str:
    """Call Halo's HaloArgumentParser on the YAML. CPU only — no GPU, no training."""
    import yaml
    from halo.configs.parser import HaloArgumentParser

    config_remote = _config_remote_path(config)
    if not Path(config_remote).is_file():
        raise FileNotFoundError(
            f"Config not mounted at {config_remote}. "
            f"Expected a file under configs/."
        )
    config_remote = _materialize_config_for_modal(config_remote)
    dataclasses = _halo_parser_dataclasses(method)
    parser = HaloArgumentParser(dataclasses)
    # Modal CPU workers have no GPU; TrainingArguments.__post_init__ refuses bf16
    # without use_cpu. Inject for key validation only — does not change launch YAMLs.
    try:
        values = yaml.safe_load(Path(config_remote).read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError(f"YAML root must be a mapping: {config_remote}")
        values = {**values, "use_cpu": True}
        parsed = parser.parse_dict(values, allow_extra_keys=False)
    except Exception as exc:
        raise RuntimeError(
            f"HaloArgumentParser FAILED for method={method!r} config={config_remote}:\n{exc}"
        ) from exc
    objs = list(parsed if isinstance(parsed, (list, tuple)) else [parsed])
    kinds = [type(obj).__name__ for obj in objs]
    tracking = []
    for obj in objs:
        for key in ("report_to", "project", "project_name", "run_name", "enable_efficiency_metrics"):
            if hasattr(obj, key):
                tracking.append(f"{type(obj).__name__}.{key}={getattr(obj, key)!r}")
    return (
        f"PASS HaloArgumentParser method={method!r} config={config_remote}\n"
        f"parsed dataclasses: {kinds}\n"
        f"tracking fields: {tracking}\n"
    )


@app.function(
    gpu="H100",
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
    nproc: int = 1,
    max_steps: int = 0,
    overrides: str = "",
    report_to_none: bool = False,
    push_settings: dict | None = None,
) -> dict:
    config_name = _resolve_config_name(config)
    config_remote = _config_remote_path(config_name)
    if not Path(config_remote).is_file():
        raise FileNotFoundError(
            f"Config not mounted at {config_remote}. "
            f"Expected a file under configs/."
        )
    config_remote = _materialize_config_for_modal(config_remote)

    rid = _run_id(method, config_name)
    run_dir = Path(RUNS_PATH) / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"

    cmd = _build_halo_argv(
        method,
        config_remote,
        dry_run=False,
        nproc=nproc,
        output_dir=str(run_dir / "output"),
        report_to_none=report_to_none,
        max_steps=max_steps if max_steps > 0 else None,
        extra_overrides=_parse_overrides(overrides),
    )

    sidecar = _sidecar_meta(config_name)
    meta = {
        "run_id": rid,
        "method": method,
        "config": config_name,
        "config_remote": config_remote,
        "halo_image": HALO_IMAGE,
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
    with log_path.open("w", encoding="utf-8") as log_f:
        log_f.write(f"$ {' '.join(shlex.quote(c) for c in cmd)}\n\n")
        log_f.flush()
        proc = subprocess.run(
            cmd,
            check=False,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ},
        )
    elapsed = time.time() - t0

    meta.update(
        {
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(elapsed, 2),
            "exit_code": proc.returncode,
            "log_path": str(log_path),
        }
    )
    _write_meta(run_dir, meta)
    # Persist run artifacts and any Trackio SQLite under HF_HOME even on failure.
    runs_vol.commit()
    hf_cache_vol.commit()

    if proc.returncode != 0:
        tail = ""
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
            tail = text[-4000:]
        except OSError:
            pass
        raise RuntimeError(
            f"halo launch failed ({proc.returncode}); see {log_path}\n{tail}"
        )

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
) -> None:
    """CPU-only: call Halo's HaloArgumentParser on the mounted YAML (no GPU)."""
    print(remote_parse_config.remote(method=method, config=config))


@app.local_entrypoint()
def launch(
    method: str = "sft",
    config: str = "path_smoke_gemma4_lora.yaml",
    nproc: int = 1,
    max_steps: int = 10,
    overrides: str = "",
    report_to_none: bool = False,
) -> None:
    """Run `halo launch` on one H100. Default max_steps=10 for path checks.

    Leaves YAML ``report_to`` alone unless ``--report-to-none`` is set (forces
    ``--report_to=none``). Composed / smoke configs use Trackio SQLite on hf-cache.
    """
    if nproc != 1:
        print(
            "warning: nproc>1 on Modal is untested here; "
            "single-GPU only until NCCL/shm is verified."
        )
    push_settings = _push_settings()
    if push_settings["push"]:
        visibility = "PUBLIC" if push_settings["public"] else "private"
        print(f"after training: push to a {visibility} Hugging Face repo (HALO_HF_PUSH=0 to skip)")
    meta = remote_launch.remote(
        method=method,
        config=config,
        nproc=nproc,
        max_steps=max_steps,
        overrides=overrides,
        report_to_none=report_to_none,
        push_settings=push_settings,
    )
    print(json.dumps(meta, indent=2, sort_keys=True))
    if meta["hf_push"]["status"] == "failed":
        print(f"\nWARNING: training succeeded but the Hub push failed: {meta['hf_push']['error']}")
