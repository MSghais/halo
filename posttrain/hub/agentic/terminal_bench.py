"""Harbor agentic evals: Terminal-Bench, Terminal-Bench-Science, and CoworkerBench.

Builds the `harbor run` command (AA settings for Terminal-Bench: 3 repeats, step caps,
30 s commands, temperature 0) and scores a finished harbor job as AA's pass@1: the mean
reward over every trial, an errored or unverified trial counting as a failure.

CoworkerBench (`mercor/coworker-bench@1`) is a living-world MCP task set. Packages default
to Fireworks ``deepseek-v4p1-flash`` for coworkers and the judge; report scores as
CoworkerBench v1.0.0 only on that route. This driver defaults to OpenRouter via
``CB_MODEL_PROVIDER=openrouter`` (dataset quickstart) so Modal smoke needs
``OPENROUTER_API_KEY`` instead. Set ``CB_MODEL_PROVIDER=fireworks`` and
``FIREWORKS_API_KEY`` for the paper route. Without the matching key the world exits on
its coworker probe and ``main`` never starts. The agent stays ``mini-swe-agent`` so the
student can be the vLLM OpenAI endpoint; Mercor's reference ``coworker-bench`` agent is
a separate host loop not wired here yet.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

HARBOR_VERSION = "0.28.0"
MINI_SWE_AGENT_VERSION = "2.4.6"
REPEATS = 3
COMMAND_TIMEOUT_SEC = 30
# Retries a trial whose sandbox or build failed; the agent's own failures are not retried.
INFRA_RETRIES = 2
MAX_OUTPUT_TOKENS = 16384
# Living-world workday: packages allow ~7200s; mini-swe command timeout must not be 30s.
COWORKER_COMMAND_TIMEOUT_SEC = 300
COWORKER_STEP_LIMIT = 2000
# Dataset quickstart preset; not the paper's Fireworks route (scores are not v1.0.0 comparable).
COWORKER_MODEL_PROVIDER = "openrouter"
COWORKER_PROVIDERS = frozenset({"openrouter", "fireworks"})


@dataclass(frozen=True)
class HarborDataset:
    ref: str  # harbor registry name@version
    step_limit: int
    agent: str = "mini-swe-agent"
    repeats: int = REPEATS
    command_timeout_sec: int = COMMAND_TIMEOUT_SEC
    # mini-swe-agent reads version / max_tokens / config_file via --ak.
    mini_swe_kwargs: bool = True


DATASETS = {
    "terminal_bench": HarborDataset("terminal-bench/terminal-bench@v4.1.0", 500),
    "terminal_bench_science": HarborDataset("terminal-bench-science/terminal-bench-science@0.1.0", 1000),
    "coworker_bench": HarborDataset(
        "mercor/coworker-bench@1",
        COWORKER_STEP_LIMIT,
        repeats=1,  # paper uses 3; one pass for smoke / cost; raise when measuring the card
        command_timeout_sec=COWORKER_COMMAND_TIMEOUT_SEC,
    ),
}

# Benchmarks whose living-world packages need a coworker/judge provider key in Harbor.
COWORKER_BENCHMARKS = frozenset({"coworker_bench"})
FIREWORKS_BENCHMARKS = COWORKER_BENCHMARKS  # alias kept for callers / refuse_all_errored


def resolve_coworker_provider(provider: str | None = None) -> str:
    """OpenRouter by default; ``CB_MODEL_PROVIDER`` or an explicit arg selects fireworks."""
    raw = (provider if provider is not None else os.environ.get("CB_MODEL_PROVIDER", "")).strip().lower()
    chosen = raw or COWORKER_MODEL_PROVIDER
    if chosen not in COWORKER_PROVIDERS:
        raise ValueError(
            f"CB_MODEL_PROVIDER must be one of {sorted(COWORKER_PROVIDERS)}, got {chosen!r}"
        )
    return chosen


def write_agent_config(benchmark: str, path: Path) -> Path:
    """mini-swe-agent overrides harbor layers over its `mini` config: step cap, command timeout."""
    dataset = DATASETS[benchmark]
    config = {
        "agent": {"step_limit": dataset.step_limit},
        "environment": {"timeout": dataset.command_timeout_sec},
        "model": {"model_kwargs": {"temperature": 0.0}},
    }
    path.write_text(yaml.safe_dump(config))
    return path


def build_harbor_argv(
    benchmark: str,
    *,
    served_model: str,
    base_url: str,
    config_file: Path,
    jobs_dir: Path,
    job_name: str,
    n_concurrent: int,
    n_tasks: int = 0,
    coworker_env: dict[str, str] | None = None,
    agent_env: dict[str, str] | None = None,
) -> list[str]:
    """`harbor run` for one dataset on Modal sandboxes; ``n_tasks`` > 0 is a smoke subset.

    ``coworker_env`` values are also passed as ``--ve KEY=VALUE`` so the verifier container
    gets literal keys (compose still reads the Harbor process env for the world service).
    ``agent_env`` becomes ``--ae KEY=VALUE`` for the agent install/run inside ``main``.
    """
    dataset = DATASETS[benchmark]
    argv = [
        "harbor", "run",
        "-d", dataset.ref,
        "-a", dataset.agent,
        "-m", f"openai/{served_model}",
        "--base-url", base_url,
    ]
    if dataset.mini_swe_kwargs:
        argv += [
            "--ak", f"version={MINI_SWE_AGENT_VERSION}",
            "--ak", f"max_tokens={MAX_OUTPUT_TOKENS}",
            "--ak", f"config_file={config_file}",
        ]
    argv += [
        "-e", "modal",
        "-n", str(n_concurrent),
        "-k", str(dataset.repeats),
        "-o", str(jobs_dir),
        "--job-name", job_name,
        "-r", str(INFRA_RETRIES),
        "--yes",  # no interactive prompt for task-declared host env vars in a container
    ]
    if n_tasks:
        argv += ["-l", str(n_tasks)]
    for key, value in sorted((agent_env or {}).items()):
        if value:
            argv += ["--ae", f"{key}={value}"]
    for key, value in sorted((coworker_env or {}).items()):
        if value:
            argv += ["--ve", f"{key}={value}"]
    return argv


def classify_harbor_exception(sample: dict | None) -> dict[str, bool | str]:
    """Compact, secret-free flags from a trial exception_info (for debug / error hints)."""
    msg = ""
    typ = ""
    if isinstance(sample, dict):
        typ = str(sample.get("exception_type") or "")
        msg = str(sample.get("exception_message") or "")
    lower = msg.lower()
    return {
        "exception_type": typ,
        "python_downloads_blocked": "python-downloads" in lower and "never" in lower,
        "uv_python_install": "uv python install" in lower,
        "mini_swe_install": "mini-swe-agent" in lower,
        "nonzero_agent_exit": typ == "NonZeroAgentExitCodeError" or "nonzeroagentexitcodeerror" in typ.lower(),
        "docker_compose_failed": "docker compose up failed" in lower,
        "world_exited": "env-world" in lower and "exited" in lower,
        "msg_head": msg[:240],
    }


def coworker_provider_env(
    *,
    provider: str | None = None,
    openrouter_api_key: str = "",
    fireworks_api_key: str = "",
) -> dict[str, str]:
    """Env the Harbor process (and verifier ``--ve``) need for world coworkers + judge."""
    chosen = resolve_coworker_provider(provider)
    env = {"CB_MODEL_PROVIDER": chosen}
    if chosen == "openrouter":
        key = (openrouter_api_key or "").strip()
        if key:
            env["OPENROUTER_API_KEY"] = key
        return env
    key = (fireworks_api_key or "").strip()
    if key:
        env["FIREWORKS_API_KEY"] = key
        env["FIREWORKS_AI_API_KEY"] = key
    return env


def require_coworker_provider_key(
    benchmarks: list[str],
    *,
    provider: str | None = None,
    openrouter_api_key: str = "",
    fireworks_api_key: str = "",
) -> str:
    """Refuse CoworkerBench when the selected provider key never reached the Harbor worker."""
    needed = COWORKER_BENCHMARKS.intersection(benchmarks)
    if not needed:
        return resolve_coworker_provider(provider)
    chosen = resolve_coworker_provider(provider)
    names = ", ".join(sorted(needed))
    if chosen == "openrouter":
        if not (openrouter_api_key or "").strip():
            raise ValueError(
                f"{names} defaults to CB_MODEL_PROVIDER=openrouter for coworkers and the judge; "
                "create Modal secret `openrouter` once "
                "(`modal secret create openrouter OPENROUTER_API_KEY=…`) "
                "or set OPENROUTER_API_KEY in posttrain/.env / the shell. "
                "For the paper Fireworks route: CB_MODEL_PROVIDER=fireworks FIREWORKS_API_KEY=…"
            )
        return chosen
    if not (fireworks_api_key or "").strip():
        raise ValueError(
            f"{names} with CB_MODEL_PROVIDER=fireworks needs FIREWORKS_API_KEY "
            "(and optionally FIREWORKS_AI_API_KEY) in the shell that runs `uv run modal run …`"
        )
    return chosen


def require_fireworks_key(benchmarks: list[str], key: str | None) -> None:
    """Deprecated alias: OpenRouter is the default; keep for older call sites/tests."""
    require_coworker_provider_key(
        benchmarks,
        provider="fireworks",
        fireworks_api_key=key or "",
    )


def _trial_reward(result: dict) -> float:
    verifier = result.get("verifier_result")
    if not verifier or not verifier.get("rewards"):
        return 0.0
    rewards = verifier["rewards"]
    if "reward" not in rewards:
        raise ValueError(f"trial {result.get('trial_name')!r} has rewards {sorted(rewards)}, no `reward` key")
    return float(rewards["reward"])


def score_job(job_dir: Path, *, refuse_all_errored: bool = False) -> dict:
    """pass@1 over all trials of a harbor job: harbor's own mean skips errored trials, AA's does not."""
    job = json.loads((job_dir / "result.json").read_text())
    total = job["n_total_trials"]
    trials = [json.loads(p.read_text()) for p in sorted(job_dir.glob("*/result.json"))]
    if len(trials) > total:
        raise ValueError(f"{job_dir} holds {len(trials)} trial results for {total} trials")
    rewards = [_trial_reward(t) for t in trials]
    errored = sum(1 for t in trials if t.get("exception_info"))
    n_errored = errored + (total - len(trials))
    if refuse_all_errored and total and n_errored == total:
        sample = next((t.get("exception_info") for t in trials if t.get("exception_info")), None)
        # #region agent log
        try:
            flags = classify_harbor_exception(sample if isinstance(sample, dict) else None)
            (job_dir / "debug-8a6f5e.ndjson").write_text(
                json.dumps(
                    {
                        "sessionId": "8a6f5e",
                        "hypothesisId": "A",
                        "location": "terminal_bench.py:score_job",
                        "message": "all trials errored",
                        "data": {"job_dir": str(job_dir), "flags": flags, "ae_uv": None},
                        "timestamp": __import__("time").time_ns() // 1_000_000,
                    }
                )
                + "\n"
            )
        except Exception:
            pass
        # #endregion
        raise RuntimeError(
            f"all {total} harbor trials errored under {job_dir}; "
            f"sample exception_info={sample!r}. "
            "For coworker_bench, confirm OPENROUTER_API_KEY (default) or FIREWORKS_API_KEY "
            "reached the Harbor worker with CB_MODEL_PROVIDER, and that Modal DinD could pull "
            "public.ecr.aws/k4t1e3r5/apex-v4-harbor-hub images."
        )
    return {
        "metrics": {"pass_at_1,harbor": sum(rewards) / total if total else 0.0},
        "n": total,
        "n_errored": n_errored,
    }
