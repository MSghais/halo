"""Terminal-Bench 4.1 and Terminal-Bench-Science 0.1 through harbor's mini-swe-agent.

Builds the `harbor run` command with Artificial Analysis's settings (3 repeats, step caps,
30 s commands, temperature 0) and scores a finished harbor job as AA's pass@1: the mean
reward over every trial, an errored or unverified trial counting as a failure.
"""

from __future__ import annotations

import json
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


@dataclass(frozen=True)
class HarborDataset:
    ref: str  # harbor registry name@version
    step_limit: int


DATASETS = {
    "terminal_bench": HarborDataset("terminal-bench/terminal-bench@v4.1.0", 500),
    "terminal_bench_science": HarborDataset("terminal-bench-science/terminal-bench-science@0.1.0", 1000),
}


def write_agent_config(benchmark: str, path: Path) -> Path:
    """mini-swe-agent overrides harbor layers over its `mini` config: step cap, command timeout."""
    config = {
        "agent": {"step_limit": DATASETS[benchmark].step_limit},
        "environment": {"timeout": COMMAND_TIMEOUT_SEC},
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
) -> list[str]:
    """`harbor run` for one dataset on Modal sandboxes; ``n_tasks`` > 0 is a smoke subset."""
    argv = [
        "harbor", "run",
        "-d", DATASETS[benchmark].ref,
        "-a", "mini-swe-agent",
        "-m", f"openai/{served_model}",
        "--base-url", base_url,
        "--ak", f"version={MINI_SWE_AGENT_VERSION}",
        "--ak", f"max_tokens={MAX_OUTPUT_TOKENS}",
        "--ak", f"config_file={config_file}",
        "-e", "modal",
        "-n", str(n_concurrent),
        "-k", str(REPEATS),
        "-o", str(jobs_dir),
        "--job-name", job_name,
        "-r", str(INFRA_RETRIES),
        "--yes",  # no interactive prompt for task-declared host env vars in a container
    ]
    if n_tasks:
        argv += ["-l", str(n_tasks)]
    return argv


def _trial_reward(result: dict) -> float:
    verifier = result.get("verifier_result")
    if not verifier or not verifier.get("rewards"):
        return 0.0
    rewards = verifier["rewards"]
    if "reward" not in rewards:
        raise ValueError(f"trial {result.get('trial_name')!r} has rewards {sorted(rewards)}, no `reward` key")
    return float(rewards["reward"])


def score_job(job_dir: Path) -> dict:
    """pass@1 over all trials of a harbor job: harbor's own mean skips errored trials, AA's does not."""
    job = json.loads((job_dir / "result.json").read_text())
    total = job["n_total_trials"]
    trials = [json.loads(p.read_text()) for p in sorted(job_dir.glob("*/result.json"))]
    if len(trials) > total:
        raise ValueError(f"{job_dir} holds {len(trials)} trial results for {total} trials")
    rewards = [_trial_reward(t) for t in trials]
    errored = sum(1 for t in trials if t.get("exception_info"))
    return {
        "metrics": {"pass_at_1,harbor": sum(rewards) / total if total else 0.0},
        "n": total,
        "n_errored": errored + (total - len(trials)),
    }
