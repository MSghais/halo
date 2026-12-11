"""Agentic AA Intelligence Index evals on Modal: vLLM-served model + agent harnesses.

One GPU function serves the model (a run's checkpoint, merged when it is an adapter, or a Hub
model) with Halo's vLLM image behind an API-keyed tunnel; CPU functions drive the harnesses
hub/benchmarks.yaml names under `harness:` and write halo-eval/v1 results beside lm-eval's.

From ``posttrain/`` (``uv run`` so host imports get ``ruamel.yaml`` / ``modal``):

  POSTTRAIN_TRACK=mistral uv run modal run modal/agent_eval_app.py::evaluate \
      --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
      --benchmarks terminal_bench --n-tasks 2 --label smoke
  POSTTRAIN_TRACK=mistral uv run modal run modal/agent_eval_app.py::evaluate \
      --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
      --benchmarks coworker_bench --n-tasks 1 --label smoke
  POSTTRAIN_TRACK=mistral uv run modal run modal/agent_eval_app.py::evaluate --run-id <run_id>

Briefcase grading needs the `llm-judge` secret (as release_app.py); harbor creates Modal
Sandboxes from inside its container. CoworkerBench defaults to OpenRouter for coworkers and
the judge (``CB_MODEL_PROVIDER=openrouter``). Create the Modal secret once
(``modal secret create openrouter OPENROUTER_API_KEY=…``); the Harbor worker reads it, so
the smoke command needs no key on the line. Optional overrides: ``posttrain/.env``, a shell
export, or ``CB_MODEL_PROVIDER=fireworks FIREWORKS_API_KEY=…`` for the paper route.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from posttrain.datasets.catalog_lib import load_benchmarks  # noqa: E402
from posttrain.hub.agentic import automationbench, briefcase, terminal_bench  # noqa: E402
from posttrain.layout import CONTAINER_MOUNT_IGNORE, CONTAINER_REPO_ROOT, POSTTRAIN_DIR, TRACK_ENV  # noqa: E402
from posttrain.modal.release_app import (  # noqa: E402
    HF_CACHE_PATH,
    RUNS_PATH,
    TRACK,
    _find_model_dir,
    _hf_secret,
    _judge_secret,
    _slug,
    hf_cache_vol,
    runs_vol,
)
from posttrain.modal.release_app import image as halo_eval_image  # noqa: E402
from posttrain.providers import resolve_model  # noqa: E402

APP_NAME = "halo-competition-agent-eval"
# OPENROUTER_API_KEY for CoworkerBench coworkers/judge (CB_MODEL_PROVIDER=openrouter default).
_openrouter_secret = modal.Secret.from_name("openrouter")
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
SERVED_MODEL = "student"
VLLM_PORT = 8000
VLLM_STARTUP_SEC = 30 * 60
MAX_OUTPUT_TOKENS = 16384
AGENT_TIMEOUT_SEC = 24 * 60 * 60
# What importing this app needs in every image (posttrain.layout, release_app, launch).
_APP_IMPORT_DEPS = ("pyyaml>=6", "ruamel.yaml")
# halo:vllm ships files under /root/.cache/huggingface; Modal refuses a volume there.
# Same hf-cache volume as release_app / halo_app, mounted at an empty path for serve.
SERVE_HF_CACHE_PATH = "/hf-cache"

_env = {
    "HF_HOME": HF_CACHE_PATH,
    "HUGGINGFACE_HUB_CACHE": f"{HF_CACHE_PATH}/hub",
    "HF_DATASETS_CACHE": f"{HF_CACHE_PATH}/datasets",
    TRACK_ENV: TRACK.name,
}


def _with_posttrain(image: modal.Image) -> modal.Image:
    return image.add_local_dir(
        str(POSTTRAIN_DIR), remote_path=f"{CONTAINER_REPO_ROOT}/posttrain", ignore=CONTAINER_MOUNT_IGNORE
    )


serve_image = _with_posttrain(
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .pip_install(*_APP_IMPORT_DEPS)
    # The image's dev mode adds unauthenticated admin routes; the tunnel is public.
    .env(
        {
            TRACK_ENV: TRACK.name,
            "HF_HOME": SERVE_HF_CACHE_PATH,
            "HUGGINGFACE_HUB_CACHE": f"{SERVE_HF_CACHE_PATH}/hub",
            "HF_DATASETS_CACHE": f"{SERVE_HF_CACHE_PATH}/datasets",
            "VLLM_SERVER_DEV_MODE": "0",
            "PYTHONPATH": f"/opt/vllm_patches:/opt/nccl_compat:{CONTAINER_REPO_ROOT}",
        }
    )
)
harbor_image = _with_posttrain(
    modal.Image.debian_slim(python_version="3.12")
    # harbor[modal] pulls a modal client; keep it the one this app is deployed with.
    .pip_install(f"harbor[modal]=={terminal_bench.HARBOR_VERSION}", f"modal=={modal.__version__}", *_APP_IMPORT_DEPS)
    .env({**_env, "PYTHONPATH": CONTAINER_REPO_ROOT})
)
automationbench_image = _with_posttrain(
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .pip_install("uv", *_APP_IMPORT_DEPS)
    .run_commands(
        f"git clone {automationbench.REPO_URL} /opt/automationbench",
        f"cd /opt/automationbench && git checkout {automationbench.COMMIT} && uv sync --frozen",
    )
    .env({**_env, "PYTHONPATH": CONTAINER_REPO_ROOT})
)
# AA-Briefcase's documented sandbox stack; the agent driver, its sandboxes and the grader share it.
briefcase_image = _with_posttrain(
    modal.Image.debian_slim(python_version="3.13")
    .apt_install(
        "texlive-latex-base", "texlive-latex-recommended", "texlive-latex-extra", "texlive-pictures",
        "texlive-fonts-recommended", "latexmk", "libreoffice-calc", "libreoffice-impress",
        "libreoffice-writer", "pandoc", "tesseract-ocr", "ffmpeg", "imagemagick", "ghostscript",
        "default-jre-headless", "chromium", "jq", "git", "fonts-dejavu", "sudo",
    )
    .pip_install(
        f"stirrup=={briefcase.STIRRUP_VERSION}", "numpy", "pandas", "polars", "scipy", "matplotlib", "plotly", "scikit-learn",
        "python-docx", "python-pptx", "openpyxl", "pymupdf", "pdfplumber", "reportlab", "weasyprint",
        "pillow", "opencv-python-headless", "moviepy", "huggingface_hub", *_APP_IMPORT_DEPS,
    )
    .run_commands("useradd -m -u 1000 -s /bin/bash user", "echo 'user ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/user")
    .env({**_env, "MPLBACKEND": "Agg", "PYTHONPATH": CONTAINER_REPO_ROOT})
)

app = modal.App(APP_NAME)


# ---------------------------------------------------------------- model


@app.function(image=halo_eval_image, cpu=8, memory=96 * 1024, timeout=2 * 60 * 60,
              volumes={HF_CACHE_PATH: hf_cache_vol, RUNS_PATH: runs_vol}, secrets=[_hf_secret])
def remote_merge_adapter(run_id: str) -> str:
    """Merge a run's newest LoRA adapter into its base once per checkpoint; returns the merged directory."""
    import torch  # noqa: PLC0415 — supplied by the Halo image
    import transformers  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415

    runs_vol.reload()
    adapter_dir = _find_model_dir(Path(RUNS_PATH) / run_id / "output")
    merged = Path(RUNS_PATH) / run_id / "merged" / adapter_dir.name
    if (merged / "config.json").is_file():
        return str(merged)
    base = json.loads((adapter_dir / "adapter_config.json").read_text())["base_model_name_or_path"]
    model_type = transformers.AutoConfig.from_pretrained(base).model_type
    model_cls = transformers.Mistral3ForConditionalGeneration if model_type == "mistral3" else transformers.AutoModelForCausalLM
    model = PeftModel.from_pretrained(model_cls.from_pretrained(base, torch_dtype=torch.bfloat16), str(adapter_dir))
    staging = merged.with_name(f"{merged.name}.partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.parent.mkdir(parents=True, exist_ok=True)
    model.merge_and_unload().save_pretrained(staging, safe_serialization=True)
    transformers.AutoProcessor.from_pretrained(base).save_pretrained(staging)
    # The run's saved tokenizer carries its trained chat template; it wins over the base's.
    if (adapter_dir / "tokenizer_config.json").is_file():
        transformers.AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(staging)
    staging.rename(merged)
    runs_vol.commit()
    return str(merged)


def _serve_args(model_path: str, api_key: str, max_model_len: int, vllm_args: str) -> list[str]:
    return [
        "vllm", "serve", model_path,
        "--served-model-name", SERVED_MODEL,
        "--api-key", api_key,
        "--host", "0.0.0.0", "--port", str(VLLM_PORT),
        "--max-model-len", str(max_model_len),
        "--enable-auto-tool-choice", "--tool-call-parser", "mistral",
        # AA's non-reasoning settings as server defaults; a client's own value wins, and every
        # harness here sends temperature 0 or none.
        "--override-generation-config", json.dumps({"temperature": 0.0, "max_new_tokens": MAX_OUTPUT_TOKENS}),
        *shlex.split(vllm_args),
    ]


def _wait_healthy(proc: subprocess.Popen, log: Path) -> None:
    deadline = time.time() + VLLM_STARTUP_SEC
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with {proc.returncode}:\n{log.read_text()[-4000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(10)
    raise TimeoutError(f"vLLM not healthy after {VLLM_STARTUP_SEC}s:\n{log.read_text()[-4000:]}")


def _verify_tool_calls(api_key: str) -> None:
    """Every harness drives the model through native tool calls: refuse a server whose parser drops them."""
    body = {
        "model": SERVED_MODEL,
        "messages": [{"role": "user", "content": "Use the get_weather tool to get the weather in Paris."}],
        "tools": [{"type": "function", "function": {
            "name": "get_weather", "description": "Current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }}],
        "tool_choice": "auto",
        "max_tokens": 256,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{VLLM_PORT}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        message = json.loads(resp.read())["choices"][0]["message"]
    if not message.get("tool_calls"):
        raise RuntimeError(
            "the served model's tool call came back as text, so no harness can act: "
            f"{(message.get('content') or '')[:500]!r}. Serve with a parser that reads it, e.g. "
            "--vllm-args '--tokenizer-mode mistral' when the checkpoint ships tekken.json"
        )


# ---------------------------------------------------------------- harnesses


def _score_harbor(
    benchmark: str,
    base_url: str,
    api_key: str,
    out_dir: str,
    n_concurrent: int,
    n_tasks: int,
    openrouter_api_key: str = "",
    fireworks_api_key: str = "",
    coworker_provider: str = "",
) -> dict:
    """harbor + mini-swe-agent on Modal Sandboxes; the agent inside each sandbox calls ``base_url``."""
    # Args win; else container env (Modal secret `openrouter` on the coworker function).
    openrouter_api_key = openrouter_api_key or os.environ.get("OPENROUTER_API_KEY", "")
    fireworks_api_key = (
        fireworks_api_key
        or os.environ.get("FIREWORKS_API_KEY", "")
        or os.environ.get("FIREWORKS_AI_API_KEY", "")
    )
    coworker_provider = coworker_provider or os.environ.get("CB_MODEL_PROVIDER", "")
    provider = terminal_bench.require_coworker_provider_key(
        [benchmark],
        provider=coworker_provider or None,
        openrouter_api_key=openrouter_api_key,
        fireworks_api_key=fireworks_api_key,
    ) if benchmark in terminal_bench.COWORKER_BENCHMARKS else ""
    coworker_env = (
        terminal_bench.coworker_provider_env(
            provider=provider,
            openrouter_api_key=openrouter_api_key,
            fireworks_api_key=fireworks_api_key,
        )
        if provider
        else {}
    )
    jobs_dir = Path(out_dir) / "harbor"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    config = terminal_bench.write_agent_config(benchmark, Path(f"/tmp/{benchmark}_mini.yaml"))
    job_name = benchmark
    shutil.rmtree(jobs_dir / job_name, ignore_errors=True)
    # harbor's Modal preflight wants token variables; inside a container Modal uses the
    # container's own identity and ignores them. CoworkerBench world/judge keys must be set
    # here: Modal functions do not see the laptop env; compose interpolates from this process.
    env = {
        **os.environ,
        "OPENAI_API_KEY": api_key,
        "MODAL_TOKEN_ID": os.environ.get("MODAL_TOKEN_ID", "in-container"),
        "MODAL_TOKEN_SECRET": os.environ.get("MODAL_TOKEN_SECRET", "in-container"),
        **coworker_env,
    }
    agent_env = {
        key: value
        for key, value in {
            # Probe only for now: whether we pass UV override is logged; fix gated on evidence.
            "UV_PYTHON_DOWNLOADS": os.environ.get("UV_PYTHON_DOWNLOADS", ""),
        }.items()
        if value
    }
    argv = terminal_bench.build_harbor_argv(
        benchmark, served_model=SERVED_MODEL, base_url=base_url, config_file=config,
        jobs_dir=jobs_dir, job_name=job_name, n_concurrent=n_concurrent, n_tasks=n_tasks,
        coworker_env=coworker_env, agent_env=agent_env,
    )
    # #region agent log
    try:
        debug_path = Path(out_dir) / "debug-8a6f5e.ndjson"
        ae_flags = [a for a in argv if a.startswith("UV_") or a.startswith("--ae")]
        payload = {
            "sessionId": "8a6f5e",
            "runId": "pre-harbor",
            "hypothesisId": "B",
            "location": "agent_eval_app.py:_score_harbor",
            "message": "harbor argv before run",
            "data": {
                "benchmark": benchmark,
                "is_coworker": benchmark in terminal_bench.COWORKER_BENCHMARKS,
                "provider": provider or None,
                "has_openrouter_key": bool(openrouter_api_key),
                "agent_env_keys": sorted(agent_env),
                "argv_has_ae_uv": any("UV_PYTHON_DOWNLOADS=" in a for a in argv),
                "ae_related": ae_flags[:20],
                "mini_swe_version": terminal_bench.MINI_SWE_AGENT_VERSION,
            },
            "timestamp": int(time.time() * 1000),
        }
        with debug_path.open("a") as fh:
            fh.write(json.dumps(payload) + "\n")
        print(f"[debug-8a6f5e] {payload['message']}: {payload['data']}", flush=True)
    except Exception as _dbg_exc:
        print(f"[debug-8a6f5e] pre-harbor log failed: {_dbg_exc}", flush=True)
    # #endregion
    subprocess.run(argv, check=True, env=env)
    runs_vol.commit()
    try:
        return terminal_bench.score_job(
            jobs_dir / job_name,
            refuse_all_errored=benchmark in terminal_bench.COWORKER_BENCHMARKS,
        )
    except RuntimeError as exc:
        # #region agent log
        try:
            sample = None
            trial_paths = sorted((jobs_dir / job_name).glob("*/result.json"))
            for p in trial_paths:
                doc = json.loads(p.read_text())
                if doc.get("exception_info"):
                    sample = doc["exception_info"]
                    break
            flags = terminal_bench.classify_harbor_exception(sample)
            payload = {
                "sessionId": "8a6f5e",
                "runId": "post-harbor",
                "hypothesisId": "A",
                "location": "agent_eval_app.py:_score_harbor",
                "message": "score_job refused",
                "data": {
                    "benchmark": benchmark,
                    "flags": flags,
                    "argv_has_ae_uv": any("UV_PYTHON_DOWNLOADS=" in a for a in argv),
                    "error_type": type(exc).__name__,
                },
                "timestamp": int(time.time() * 1000),
            }
            with (Path(out_dir) / "debug-8a6f5e.ndjson").open("a") as fh:
                fh.write(json.dumps(payload) + "\n")
            job_dbg = jobs_dir / job_name / "debug-8a6f5e.ndjson"
            if job_dbg.is_file():
                with (Path(out_dir) / "debug-8a6f5e.ndjson").open("a") as fh:
                    fh.write(job_dbg.read_text())
            print(f"[debug-8a6f5e] {payload['message']}: {payload['data']}", flush=True)
            runs_vol.commit()
        except Exception as _dbg_exc:
            print(f"[debug-8a6f5e] post-harbor log failed: {_dbg_exc}", flush=True)
        # #endregion
        raise


@app.function(image=harbor_image, cpu=4, memory=16 * 1024, timeout=AGENT_TIMEOUT_SEC, volumes={RUNS_PATH: runs_vol})
def run_terminal_bench(
    benchmark: str,
    base_url: str,
    api_key: str,
    out_dir: str,
    n_concurrent: int,
    n_tasks: int,
    openrouter_api_key: str = "",
    fireworks_api_key: str = "",
    coworker_provider: str = "",
) -> dict:
    """Terminal-Bench / Terminal-Bench-Science (no OpenRouter secret)."""
    return _score_harbor(
        benchmark, base_url, api_key, out_dir, n_concurrent, n_tasks,
        openrouter_api_key, fireworks_api_key, coworker_provider,
    )


@app.function(
    image=harbor_image, cpu=4, memory=16 * 1024, timeout=AGENT_TIMEOUT_SEC,
    volumes={RUNS_PATH: runs_vol}, secrets=[_openrouter_secret],
)
def run_coworker_bench(
    base_url: str,
    api_key: str,
    out_dir: str,
    n_concurrent: int,
    n_tasks: int,
    openrouter_api_key: str = "",
    fireworks_api_key: str = "",
    coworker_provider: str = "",
) -> dict:
    """CoworkerBench: Modal secret `openrouter` supplies OPENROUTER_API_KEY by default."""
    return _score_harbor(
        "coworker_bench", base_url, api_key, out_dir, n_concurrent, n_tasks,
        openrouter_api_key, fireworks_api_key, coworker_provider,
    )


@app.function(image=automationbench_image, cpu=4, memory=16 * 1024, timeout=AGENT_TIMEOUT_SEC, volumes={RUNS_PATH: runs_vol})
def run_automationbench(base_url: str, api_key: str, out_dir: str, n_concurrent: int, n_tasks: int) -> dict:
    export = Path(out_dir) / "automationbench.json"
    export.parent.mkdir(parents=True, exist_ok=True)
    argv = automationbench.build_argv(
        served_model=SERVED_MODEL, base_url=base_url, export_json=export,
        max_concurrent=n_concurrent, num_examples=n_tasks or -1,
    )
    subprocess.run(argv, check=True, cwd="/opt/automationbench", env={**os.environ, "OPENAI_API_KEY": api_key})
    runs_vol.commit()
    return automationbench.score_export(export)


@app.function(image=briefcase_image, cpu=4, memory=16 * 1024, timeout=AGENT_TIMEOUT_SEC,
              volumes={RUNS_PATH: runs_vol, HF_CACHE_PATH: hf_cache_vol}, secrets=[_hf_secret, _judge_secret])
def run_briefcase(base_url: str, api_key: str, out_dir: str, n_tasks: int, max_model_len: int, vision: bool) -> dict:
    """Stirrup agent per task in its own offline sandbox, then the LLM judge on the rubric checks."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 — supplied by the Briefcase image

    from posttrain.hub.agentic.briefcase_agent import run_task  # noqa: PLC0415 — needs stirrup
    from posttrain.hub.agentic.briefcase_artifacts import deliverable_blocks  # noqa: PLC0415 — needs office libs

    inputs_root = f"briefcase/{briefcase.REVISION}"
    root = Path(HF_CACHE_PATH) / inputs_root
    snapshot_download(briefcase.DATASET, repo_type="dataset", revision=briefcase.REVISION,
                      local_dir=root, ignore_patterns=["submissions/*"])
    hf_cache_vol.commit()
    tasks = briefcase.load_tasks(root)[: n_tasks or None]
    out = Path(out_dir) / "briefcase"

    async def run_one(task: dict) -> dict:
        task_dir = out / task["task_id"]
        try:
            return await run_task(
                root, task, out_dir=task_dir, image=briefcase_image, inputs=hf_cache_vol,
                inputs_root=inputs_root, served_model=SERVED_MODEL, base_url=base_url, api_key=api_key,
                # Below the server's limit so Stirrup summarizes before vLLM rejects a request.
                context_window_tokens=max_model_len - MAX_OUTPUT_TOKENS, max_output_tokens=MAX_OUTPUT_TOKENS,
                vision=vision,
            )
        except Exception as exc:  # an agent crash (token cap, context overflow) fails its task, not the run
            return {"task_id": task["task_id"], "finished": False, "error": f"{type(exc).__name__}: {exc}"[:2000],
                    "submitted": []}

    async def run_all() -> list[dict]:
        return await asyncio.gather(*(run_one(task) for task in tasks))

    runs = asyncio.run(run_all())
    submissions = {
        r["task_id"]: {name: deliverable_blocks(out / r["task_id"] / name) for name in r["submitted"]} for r in runs
    }
    result = briefcase.grade(root, submissions, [t["task_id"] for t in tasks])
    (out / "verdicts.json").write_text(json.dumps({"runs": runs, "verdicts": result.pop("verdicts")}, indent=2))
    runs_vol.commit()
    judge_model = resolve_model(os.environ.get("JUDGE_PROVIDER", "openai"), os.environ.get("JUDGE_MODEL"))
    return {**result, "judge_model": judge_model}


def _spawn_harbor(bench: str, a: dict):
    keys = (a.get("openrouter_api_key", ""), a.get("fireworks_api_key", ""), a.get("coworker_provider", ""))
    if bench in terminal_bench.COWORKER_BENCHMARKS:
        return run_coworker_bench.spawn(
            a["base_url"], a["api_key"], a["out_dir"], a["concurrency"], a["n_tasks"], *keys,
        )
    return run_terminal_bench.spawn(
        bench, a["base_url"], a["api_key"], a["out_dir"], a["concurrency"], a["n_tasks"], *keys,
    )


_HARNESS_FUNCTIONS = {
    "harbor": _spawn_harbor,
    "automationbench": lambda bench, a: run_automationbench.spawn(a["base_url"], a["api_key"], a["out_dir"], a["concurrency"], a["n_tasks"]),
    "stirrup": lambda bench, a: run_briefcase.spawn(a["base_url"], a["api_key"], a["out_dir"], a["n_tasks"], a["max_model_len"], a["vision"]),
}


# ---------------------------------------------------------------- orchestration


@app.function(image=serve_image, gpu=TRACK.gpu, timeout=AGENT_TIMEOUT_SEC,
              volumes={SERVE_HF_CACHE_PATH: hf_cache_vol, RUNS_PATH: runs_vol}, secrets=[_hf_secret])
def remote_agent_evaluate(
    benchmarks: list[str], run_id: str = "", model: str = "", label: str = "", n_tasks: int = 0,
    max_model_len: int = 131072, vllm_args: str = "", concurrency: int = 16, vision: bool = True,
    openrouter_api_key: str = "", fireworks_api_key: str = "", coworker_provider: str = "",
) -> dict:
    """Serve one model and run each benchmark's harness against it; writes halo-eval/v1 results."""
    if bool(run_id) == bool(model):
        raise ValueError("pass exactly one of --run-id (trained run) or --model (Hub model)")
    # OpenRouter key is resolved in run_terminal_bench from Modal secret `openrouter`.
    if terminal_bench.COWORKER_BENCHMARKS.intersection(benchmarks):
        provider = terminal_bench.resolve_coworker_provider(coworker_provider or None)
        if provider == "fireworks":
            terminal_bench.require_coworker_provider_key(
                benchmarks,
                provider=provider,
                fireworks_api_key=fireworks_api_key,
            )
        coworker_provider = provider
    runs_vol.reload()
    harness = {b: load_benchmarks()[b]["harness"] for b in benchmarks}
    if run_id:
        model_dir = _find_model_dir(Path(RUNS_PATH) / run_id / "output")
        model_path = remote_merge_adapter.remote(run_id) if (model_dir / "adapter_config.json").is_file() else str(model_dir)
        runs_vol.reload()
        out_root = Path(RUNS_PATH) / run_id / "eval"
    else:
        model_path = model
        out_root = Path(RUNS_PATH) / "baselines" / _slug(model) / "eval"
    started = datetime.now(UTC)
    label = label or started.strftime("%Y%m%dT%H%M%SZ")
    out_dir = out_root / _slug(label)
    artifacts = out_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    runs_vol.commit()

    api_key = secrets.token_urlsafe(32)
    log = artifacts / "vllm.log"
    with log.open("w") as log_file:
        proc = subprocess.Popen(_serve_args(model_path, api_key, max_model_len, vllm_args),
                                stdout=log_file, stderr=subprocess.STDOUT)
    try:
        _wait_healthy(proc, log)
        _verify_tool_calls(api_key)
        with modal.forward(VLLM_PORT) as tunnel:
            args = {
                "base_url": f"{tunnel.url}/v1",
                "api_key": api_key,
                "out_dir": str(artifacts),
                "concurrency": concurrency,
                "n_tasks": n_tasks,
                "max_model_len": max_model_len,
                "vision": vision,
                "openrouter_api_key": openrouter_api_key,
                "fireworks_api_key": fireworks_api_key,
                "coworker_provider": coworker_provider,
            }
            calls = {b: _HARNESS_FUNCTIONS[harness[b]](b, args) for b in benchmarks}
            scores, failed = {}, {}
            for b, call in calls.items():
                try:
                    scores[b] = call.get()
                except Exception as exc:  # one harness failing must not discard the others' scores
                    failed[b] = f"{type(exc).__name__}: {exc}"[:2000]
    finally:
        proc.terminate()
        proc.wait(timeout=120)

    summary = {
        "schema": "halo-eval/v1",
        "subject": "run" if run_id else "baseline",
        "run_id": run_id or None,
        "label": label,
        "model": {"pretrained": model_path},
        "harness": "agentic",
        "served_by": VLLM_IMAGE,
        "tasks_requested": benchmarks,
        "limit": n_tasks or None,
        "max_model_len": max_model_len,
        "vllm_args": vllm_args,
        "started_at": started.isoformat(),
        "elapsed_sec": round((datetime.now(UTC) - started).total_seconds(), 1),
        "claim": False,
        "failed": failed,
        "tasks": {
            b: {
                "metrics": {k: {"value": v, "stderr": None} for k, v in s["metrics"].items()},
                "n": s["n"], "n_errored": s.get("n_errored"), "harness": harness[b], "judge_model": s.get("judge_model"),
                "n_original": None, "num_fewshot": None, "version": None, "parent": None, "subtasks": None,
            }
            for b, s in scores.items()
        },
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    runs_vol.commit()
    summary["path"] = str(out_dir)
    return summary


def _load_posttrain_dotenv() -> None:
    """Fill missing os.environ keys from posttrain/.env (git-ignored); never overrides a set var."""
    path = POSTTRAIN_DIR / ".env"
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or key in os.environ:
            continue
        os.environ[key] = value.strip().strip("'").strip('"')


@app.local_entrypoint()
def evaluate(
    run_id: str = "",
    model: str = "",
    benchmarks: str = "",
    label: str = "",
    n_tasks: int = 0,
    max_model_len: int = 131072,
    vllm_args: str = "",
    concurrency: int = 16,
    no_vision: bool = False,
) -> None:
    """Agentic benchmarks (hub/benchmarks.yaml rows with `harness:`); --n-tasks > 0 is a smoke."""
    _load_posttrain_dotenv()
    table = load_benchmarks()
    runnable = sorted(b for b, spec in table.items() if spec.get("harness") in _HARNESS_FUNCTIONS)
    chosen = [b.strip() for b in benchmarks.split(",") if b.strip()] or runnable
    unknown = [b for b in chosen if b not in runnable]
    if unknown:
        raise SystemExit(f"not agentic benchmarks: {unknown}; choose from {runnable}")
    # Optional local overrides; CoworkerBench OpenRouter key normally comes from Modal secret
    # `openrouter` inside run_terminal_bench (no export needed on the smoke command).
    openrouter_api_key = os.environ.get("OPENROUTER_API_KEY", "")
    fireworks_api_key = os.environ.get("FIREWORKS_API_KEY", "") or os.environ.get("FIREWORKS_AI_API_KEY", "")
    coworker_provider = os.environ.get("CB_MODEL_PROVIDER", "")
    if terminal_bench.COWORKER_BENCHMARKS.intersection(chosen):
        provider = terminal_bench.resolve_coworker_provider(coworker_provider or None)
        if provider == "fireworks" and not fireworks_api_key.strip():
            raise SystemExit(
                "coworker_bench with CB_MODEL_PROVIDER=fireworks needs FIREWORKS_API_KEY "
                "in the shell or posttrain/.env (OpenRouter is the default via Modal secret "
                "`openrouter`)"
            )
    # #region agent log
    _dbg_log = Path("/home/msg-encrypted/Documents/dev/hackathon/halo-private/.cursor/debug-8a6f5e.log")
    try:
        _dbg_log.parent.mkdir(parents=True, exist_ok=True)
        with _dbg_log.open("a") as fh:
            fh.write(json.dumps({
                "sessionId": "8a6f5e", "runId": "local-start", "hypothesisId": "C",
                "location": "agent_eval_app.py:evaluate", "message": "local evaluate start",
                "data": {
                    "chosen": chosen,
                    "has_local_openrouter": bool(openrouter_api_key),
                    "coworker_provider": coworker_provider or terminal_bench.COWORKER_MODEL_PROVIDER,
                    "uv_python_downloads_env": os.environ.get("UV_PYTHON_DOWNLOADS", ""),
                },
                "timestamp": int(time.time() * 1000),
            }) + "\n")
    except Exception:
        pass
    # #endregion
    summary = remote_agent_evaluate.remote(
        chosen, run_id=run_id, model=model, label=label, n_tasks=n_tasks, max_model_len=max_model_len,
        vllm_args=vllm_args, concurrency=concurrency, vision=not no_vision,
        openrouter_api_key=openrouter_api_key, fireworks_api_key=fireworks_api_key,
        coworker_provider=coworker_provider,
    )
    # #region agent log
    try:
        failed = summary.get("failed") or {}
        cw = str(failed.get("coworker_bench") or "")
        flags = {
            "python_downloads_blocked": "python-downloads" in cw.lower() and "never" in cw.lower(),
            "uv_python_install": "uv python install" in cw.lower(),
            "mini_swe_install": "mini-swe-agent" in cw.lower(),
            "nonzero_agent_exit": "NonZeroAgentExitCodeError" in cw,
            "failed_keys": sorted(failed),
            "failed_head": cw[:300],
        }
        with _dbg_log.open("a") as fh:
            fh.write(json.dumps({
                "sessionId": "8a6f5e", "runId": "local-end", "hypothesisId": "A",
                "location": "agent_eval_app.py:evaluate", "message": "local evaluate finished",
                "data": flags, "timestamp": int(time.time() * 1000),
            }) + "\n")
        rel_dbg = summary["path"].removeprefix(RUNS_PATH + "/") + "/artifacts/debug-8a6f5e.ndjson"
        print(f"[debug-8a6f5e] also fetch: modal volume get halo-competition-runs {rel_dbg} /tmp/debug-8a6f5e.ndjson")
    except Exception:
        pass
    # #endregion
    print(json.dumps(summary, indent=2, default=str))
    rel = summary["path"].removeprefix(RUNS_PATH + "/")
    print(f"\nfetch: modal volume get halo-competition-runs {rel} runs/{rel}")
