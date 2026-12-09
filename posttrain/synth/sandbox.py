"""Run untrusted Python in a locked-down Docker container: no network, read-only root, capped resources."""

from __future__ import annotations

import shutil
import subprocess
import uuid
from collections.abc import Mapping
from dataclasses import dataclass

from posttrain.synth.config import SandboxSettings

MAX_OUTPUT_CHARS = 20_000


@dataclass(frozen=True)
class SandboxResult:
    """``status`` is ``ok`` (exit 0), ``error`` (non-zero exit) or ``timeout``."""

    status: str
    stdout: str
    stderr: str


def _docker_argv(settings: SandboxSettings, name: str, env: Mapping[str, str]) -> list[str]:
    argv = [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--read-only", "--tmpfs", "/tmp:size=16m",
        "--memory", settings.memory, "--memory-swap", settings.memory,
        "--cpus", "1", "--pids-limit", "64",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
    ]
    for key, value in env.items():
        argv += ["-e", f"{key}={value}"]
    # The inner timeout kills a runaway loop even if the outer docker client hangs.
    return argv + [settings.image, "timeout", "-s", "KILL", str(settings.timeout_s), "python", "-I", "-"]


def run_python(
    code: str, *, settings: SandboxSettings, env: Mapping[str, str] | None = None
) -> SandboxResult:
    """Run ``code`` as a script on stdin inside the sandbox and capture its output."""
    name = f"synth-sandbox-{uuid.uuid4().hex[:12]}"
    try:
        proc = subprocess.run(
            _docker_argv(settings, name, env or {}),
            input=code,
            capture_output=True,
            text=True,
            timeout=settings.timeout_s + 20,
            check=False,
        )
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True, check=False)
        return SandboxResult("timeout", "", "sandbox timed out")
    stdout, stderr = proc.stdout[:MAX_OUTPUT_CHARS], proc.stderr[:MAX_OUTPUT_CHARS]
    if proc.returncode == 137:  # SIGKILL from the inner timeout or the memory cap
        return SandboxResult("timeout", stdout, stderr or "killed (time or memory limit)")
    if proc.returncode == 125:  # docker itself failed (bad image, daemon down)
        raise RuntimeError(f"sandbox could not start a container: {stderr.strip()}")
    return SandboxResult("ok" if proc.returncode == 0 else "error", stdout, stderr)


def verify_sandbox(settings: SandboxSettings) -> None:
    """Raise when Docker or the sandbox image is unusable, before any teacher call is paid for."""
    if shutil.which("docker") is None:
        raise RuntimeError("code mode needs Docker on PATH to run teacher code in a sandbox")
    probe = subprocess.run(
        ["docker", "image", "inspect", settings.image], capture_output=True, check=False
    )
    if probe.returncode != 0:
        raise RuntimeError(
            f"sandbox image {settings.image!r} is not present locally; run `docker pull {settings.image}`"
        )
    result = run_python("print(6 * 7)", settings=settings)
    if result.status != "ok" or result.stdout.strip() != "42":
        raise RuntimeError(f"sandbox self-test failed ({result.status}): {result.stderr.strip()}")
