"""Small-model dataset tests on Modal: LoRA / QLoRA / full FT per catalog domain.

Cheap GPUs (L4 / L40S), 0.4–1.7B students, ~10–30 min per cell. Use it to rank dataset
mixes before an H100 Halo run (modal/halo_app.py). NOT Halo; results are never a claim.

From the repo root (halo-competition/):

    # one cell: math mix, LoRA, default student (qwen2.5-0.5b)
    uv run modal run small_train/modal_app.py::train --domain math --mode lora

    # one source alone, QLoRA, no lm-eval (loss only, fastest)
    uv run modal run small_train/modal_app.py::train --sources math_metamath --mode qlora --skip-lm-eval

    # grid: domains × modes (+ each source alone), in parallel containers
    uv run modal run small_train/modal_app.py::sweep --domains general,math,finance \\
        --modes lora,qlora,full --per-source --tag dec02-a

    # per-step Trainer log (lr, grad_norm, loss, held-out loss per source)
    uv run modal run small_train/modal_app.py::logs --run-id <run id or unique substring>

    # table of results (also written to small_train/results/)
    uv run modal run small_train/modal_app.py::report --tag dec02-a

Outputs: Modal volume ``halo-small-train`` → ``/runs/<run_id>/result.json`` and cached
base-model scores under ``/runs/baselines/<student>/``.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal

try:  # local side only: entrypoints build configs / tables; containers never need it
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cells
except ImportError:
    cells = None  # type: ignore[assignment]

APP_NAME = "halo-small-train"
MODAL_TRACKIO_PROJECT = "halo-small-train-modal"
HF_CACHE_PATH = "/root/.cache/huggingface"
RUNS_PATH = "/runs"
REMOTE_ROOT = "/workspace/posttrain"

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent

# Default GPU per mode. Full FT keeps fp32 master weights + AdamW (~16 B/param).
DEFAULT_GPU = {"lora": "L4", "qlora": "L4", "full": "L40S"}

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("halo-small-train", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.6",
        "transformers>=4.57,<5",
        "peft>=0.17",
        "accelerate>=1.10",
        "bitsandbytes>=0.47",
        "datasets>=3",
        "lm-eval[ifeval]>=0.4.9,<0.5",
        "pyyaml>=6",
        "jinja2>=3",
        "tensorboard>=2.17",
        "trackio<0.21",  # 0.21+ needs huggingface-hub 1.x (transformers 5)
    )
    .env(
        {
            "HF_HOME": HF_CACHE_PATH,
            "HUGGINGFACE_HUB_CACHE": f"{HF_CACHE_PATH}/hub",
            "HF_DATASETS_CACHE": f"{HF_CACHE_PATH}/datasets",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    # Same relative layout as the repo, so data.py / train_core.py resolve paths unchanged.
    .add_local_dir(
        str(_ROOT / "datasets"),
        remote_path=f"{REMOTE_ROOT}/datasets",
        ignore=["out", "fixtures", "**/__pycache__", "*.pyc"],
    )
    .add_local_dir(
        str(_ROOT / "hub"), remote_path=f"{REMOTE_ROOT}/hub", ignore=["**/__pycache__", "*.pyc"]
    )
    .add_local_dir(
        str(_ROOT / "tracks"),
        remote_path=f"{REMOTE_ROOT}/tracks",
        ignore=["**/generated", "**/__pycache__", "*.pyc"],
    )
    .add_local_dir(
        str(_HERE),
        remote_path=f"{REMOTE_ROOT}/small_train",
        ignore=["results", "**/__pycache__", "*.pyc"],
    )
)

app = modal.App(APP_NAME, image=image)
_hf_secret = modal.Secret.from_name("huggingface")
_VOLUMES = {HF_CACHE_PATH: hf_cache_vol, RUNS_PATH: runs_vol}


def _core():
    path = f"{REMOTE_ROOT}/small_train"
    if Path(path).is_dir():
        if path not in sys.path:
            sys.path.insert(0, path)
    elif str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    import train_core

    return train_core


# ---------------------------------------------------------------- remote


@app.function(gpu="L4", timeout=6 * 60 * 60, volumes=_VOLUMES, secrets=[_hf_secret])
def remote_train(cfg: dict) -> dict:
    trackio_dir = Path(HF_CACHE_PATH) / "trackio"
    trackio_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRACKIO_DIR"] = str(trackio_dir)
    os.environ.pop("TRACKIO_SPACE_ID", None)
    os.environ.pop("TRACKIO_SERVER_URL", None)
    core = _core()
    runs_vol.reload()  # see baselines another container just wrote
    result = core.run({**cfg, "project": MODAL_TRACKIO_PROJECT}, Path(RUNS_PATH))
    runs_vol.commit()
    hf_cache_vol.commit()
    return result


@app.function(gpu="L4", timeout=3 * 60 * 60, volumes=_VOLUMES, secrets=[_hf_secret])
def remote_baseline(student: str, tasks: list[str], limit: int, batch_size: int, seed: int) -> dict:
    core = _core()
    runs_vol.reload()
    scores = core.baseline(student, tasks, limit=limit, batch_size=batch_size, seed=seed,
                           runs_dir=Path(RUNS_PATH))
    runs_vol.commit()
    hf_cache_vol.commit()
    return scores


@app.function(cpu=1, memory=1024, timeout=600, volumes={RUNS_PATH: runs_vol})
def remote_results(tag: str = "") -> list[dict]:
    out = []
    for path in sorted(Path(RUNS_PATH).glob("*/result.json")):
        try:
            res = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if tag and (res.get("config") or {}).get("tag") != tag:
            continue
        res.pop("traceback", None)
        (res.get("train") or {}).pop("loss_curve", None)
        out.append(res)
    return out


@app.function(cpu=1, memory=1024, timeout=600, volumes={RUNS_PATH: runs_vol})
def remote_log(run_id: str) -> dict:
    run_dir = Path(RUNS_PATH) / run_id
    if not run_dir.is_dir():
        hits = sorted(p.name for p in Path(RUNS_PATH).iterdir() if run_id in p.name)
        if len(hits) != 1:
            raise FileNotFoundError(f"run {run_id!r}: {len(hits)} matches {hits[:10]}")
        run_dir = Path(RUNS_PATH) / hits[0]
    log = run_dir / "trainer_log.jsonl"
    res = run_dir / "result.json"
    return {
        "run_id": run_dir.name,
        "log": [json.loads(x) for x in log.read_text().splitlines()] if log.is_file() else [],
        "result": json.loads(res.read_text()) if res.is_file() else {},
    }


# ---------------------------------------------------------------- local helpers


def _spawn(cfg: dict, gpu: str):
    g = gpu or DEFAULT_GPU[cfg["mode"]]
    cfg["gpu"] = g
    return remote_train.with_options(gpu=g).spawn(cfg)


# ---------------------------------------------------------------- entrypoints

@app.local_entrypoint()
def train(
    domain: str = "",
    sources: str = "",
    student: str = "",
    mode: str = "lora",
    n_train: int = 2000,
    n_eval: int = 200,
    max_length: int = 1024,
    epochs: float = 1.0,
    max_steps: int = 0,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 0.0,
    lora_r: int = 16,
    lora_alpha: int = 32,
    tasks: str = "",
    extra_tasks: str = "",
    eval_limit: int = 100,
    eval_batch_size: int = 16,
    skip_lm_eval: bool = False,
    halo_only: bool = False,
    seed: int = 0,
    tag: str = "",
    gpu: str = "",
    save_model: bool = False,
    eval_points: int = 5,
    logging_steps: int = 0,
    lr_scheduler: str = "cosine",
    warmup_ratio: float = 0.03,
    report_to: str = "tensorboard,trackio",
    trackio_run: str = "stable",
    data_mode: str = "auto",
    shuffle_buffer: int = 5000,
    stream_timeout: float = 120.0,
    max_shards: int = 1,
    refresh_data: bool = False,
) -> None:
    """Run one cell (domain or --sources) × one --mode on one GPU.

    --n-train / --n-eval rows are split equally across sources; held-out eval rows come
    from the same streams. --max-steps 0 trains --epochs over the slice. lm-eval runs the
    domain's eval_benchmarks (or --tasks) with --eval-limit examples per task, plus
    --extra-tasks as a forgetting guard (e.g. arc_easy,hellaswag).
    --trackio-run stable (default) overwrites the same Trackio name; unique stamps a new run.
    """
    cfg = cells.base_cfg(**{k: v for k, v in locals().items() if k != "gpu"})
    print(f"launching {cfg['run_id']} on {gpu or DEFAULT_GPU[mode]}")
    res = _spawn(cfg, gpu).get()
    print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=2, default=str))
    if res.get("traceback"):
        print(res["traceback"], file=sys.stderr)
    print("\n" + cells.short(res))


@app.local_entrypoint()
def sweep(
    domains: str = "",
    source_sets: str = "",
    students: str = "",
    modes: str = "lora",
    per_source: bool = False,
    n_train: int = 2000,
    n_eval: int = 200,
    max_length: int = 1024,
    epochs: float = 1.0,
    max_steps: int = 0,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 0.0,
    lora_r: int = 16,
    lora_alpha: int = 32,
    extra_tasks: str = "",
    eval_limit: int = 100,
    eval_batch_size: int = 16,
    skip_lm_eval: bool = False,
    halo_only: bool = False,
    seed: int = 0,
    tag: str = "",
    gpu: str = "",
    eval_points: int = 5,
    logging_steps: int = 0,
    lr_scheduler: str = "cosine",
    warmup_ratio: float = 0.03,
    report_to: str = "tensorboard,trackio",
    trackio_run: str = "stable",
    data_mode: str = "auto",
    shuffle_buffer: int = 5000,
    stream_timeout: float = 120.0,
    max_shards: int = 1,
    refresh_data: bool = False,
) -> None:
    """Grid: (domain mixes [+ each source alone] + --source-sets) × students × modes.

    --source-sets "math_openr1;math_metamath,math_gsm8k_train" adds one cell per
    ';'-separated set (evaluated on the domain of the first entry's catalog domain mix
    when it has one; pass --domains too to pin the eval tasks).
    --trackio-run stable (default) overwrites the same Trackio name; unique stamps a new run.
    """
    sys.path.insert(0, str(_HERE))
    import data as catalog_data  # local: resolve sources / tasks before spawning

    tag = tag or datetime.now(timezone.utc).strftime("sweep-%Y%m%dT%H%M")
    grid: list[tuple[str | None, list[str] | None]] = []
    for d in cells.csv_list(domains):
        grid.append((d, None))
        if per_source:
            srcs, _ = catalog_data.domain_sources(d, halo_only=halo_only)
            if len(srcs) > 1:
                grid += [(d, [s.entry_id]) for s in srcs]
    entries = catalog_data.all_entries()
    pinned = cells.csv_list(domains)[0] if len(cells.csv_list(domains)) == 1 else None
    for raw in [s for s in source_sets.split(";") if s.strip()]:
        ids = cells.csv_list(raw)
        dom = pinned or (entries.get(ids[0]) or {}).get("domain")
        grid.append((dom, ids))
    if not grid:
        raise SystemExit("pass --domains and/or --source-sets")

    cfgs = []
    for dom, ids in grid:
        for st in cells.csv_list(students) or [""]:
            for m in cells.csv_list(modes):
                cfgs.append(cells.base_cfg(
                    domain=dom or "", sources=",".join(ids or []), student=st, mode=m,
                    n_train=n_train, n_eval=n_eval, max_length=max_length, epochs=epochs,
                    max_steps=max_steps, batch_size=batch_size, grad_accum=grad_accum, lr=lr,
                    lora_r=lora_r, lora_alpha=lora_alpha, tasks="", extra_tasks=extra_tasks,
                    eval_limit=eval_limit, eval_batch_size=eval_batch_size,
                    skip_lm_eval=skip_lm_eval, halo_only=halo_only, seed=seed, tag=tag,
                    save_model=False, eval_points=eval_points, logging_steps=logging_steps,
                    lr_scheduler=lr_scheduler, warmup_ratio=warmup_ratio, report_to=report_to,
                    trackio_run=trackio_run,
                    data_mode=data_mode, shuffle_buffer=shuffle_buffer,
                    stream_timeout=stream_timeout, max_shards=max_shards,
                    refresh_data=refresh_data,
                ))
    print(f"sweep {tag}: {len(cfgs)} cells")
    for c in cfgs:
        print(f"  {c['run_id']}")

    # Pre-warm base-model lm-eval once per student over every task its cells need, so
    # parallel cells read the per-task cache instead of evaluating the same task twice.
    if not skip_lm_eval:
        need: dict[str, list[str]] = {}
        for c in cfgs:
            srcs = catalog_data.sources_by_ids(c["sources"]) if c["sources"] else []
            t, _ = catalog_data.cell_tasks(c["domain"], srcs, extra=c["extra_tasks"])
            have = need.setdefault(c["student"] or "", [])
            have += [x for x in t if x not in have]
        need = {st: t for st, t in need.items() if t}
        if need:
            print(f"baselines: {len(need)} student(s); cached tasks are not evaluated again")
            calls = [remote_baseline.spawn(st or None, t, eval_limit, eval_batch_size, seed)
                     for st, t in need.items()]
            for call in calls:
                call.get()

    calls = [(c, _spawn(c, gpu)) for c in cfgs]
    results = []
    for c, call in calls:
        try:
            res = call.get()
        except Exception as exc:  # noqa: BLE001 — container-level failure
            res = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "config": c}
        results.append(res)
        print(cells.short(res))
    cells.write_report(results, tag)


@app.local_entrypoint()
def report(tag: str = "") -> None:
    """Collect result.json from the volume (optionally one sweep --tag) into a table."""
    results = remote_results.remote(tag)
    if not results:
        print("no results" + (f" for tag {tag!r}" if tag else ""))
        return
    cells.write_report(results, tag)


@app.local_entrypoint()
def logs(run_id: str) -> None:
    """Print one run's Trainer log: step, lr, grad_norm, train loss, held-out losses.

    --run-id accepts any unique substring of the run id (see ::report).
    """
    got = remote_log.remote(run_id)
    rows = got["log"]
    if not rows:
        print(f"no trainer_log.jsonl for {got['run_id']} (status: {got['result'].get('status')})")
        return
    cells.print_log(got["run_id"], rows)
    print(f"\nTensorBoard: modal volume get halo-small-train {got['run_id']}/tb ./tb && tensorboard --logdir ./tb")
    project = (got["result"].get("config") or {}).get("project") or APP_NAME
    print(
        f"Trackio:     mkdir -p ./trackio-modal && modal volume get hf-cache "
        f"trackio/{project}.db ./trackio-modal/{project}.db && "
        f"TRACKIO_DIR=./trackio-modal uvx 'trackio<0.21' show --project {project}"
    )


@app.local_entrypoint()
def baseline(student: str = "", domain: str = "", tasks: str = "", eval_limit: int = 100,
             eval_batch_size: int = 16, seed: int = 0) -> None:
    """Base-model lm-eval only (cached), e.g. to compare students before training."""
    sys.path.insert(0, str(_HERE))
    import data as catalog_data

    t = cells.csv_list(tasks) or (catalog_data.domain_tasks(domain)[0] if domain else [])
    if not t:
        raise SystemExit("pass --domain or --tasks")
    print(json.dumps(remote_baseline.remote(student or None, t, eval_limit, eval_batch_size, seed),
                     indent=2))
