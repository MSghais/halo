"""AA-Briefcase-Lite agent runs: Stirrup's agent loop over a Modal Sandbox per task.

The sandbox is offline, starts from the Briefcase image, holds the task inputs read-only at
/home/user/shared and /home/user/week, and runs commands as the unprivileged `user`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import shlex
from pathlib import Path, PurePosixPath

import modal
from pydantic import BaseModel, Field
from stirrup import Agent, ImageContentBlock, Tool, ToolResult, ToolUseCountMetadata
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools import SIMPLE_FINISH_TOOL, ViewImageToolProvider
from stirrup.tools.code_backends.base import CodeExecToolProvider, CommandResult, OutputSourceRoot

from posttrain.hub.agentic.briefcase import (
    ABANDON_TOOL,
    HOME,
    MAX_TURNS,
    SHELL_TIMEOUT_SEC,
    system_prompt,
    task_prompt,
)

SANDBOX_APP = "halo-briefcase-sandboxes"
SANDBOX_LIFETIME_SEC = 8 * 60 * 60
# TeX, LibreOffice and FFmpeg renders must fit the 20-minute command limit.
SANDBOX_CPU = 4
SANDBOX_MEMORY_MB = 8192
INPUTS_MOUNT = "/inputs"
# Grace beyond the command timeout before the exec call itself is abandoned.
EXEC_GRACE_SEC = 60


class AbandonParams(BaseModel):
    reason: str = Field(description="Why the task cannot be completed.")


ABANDON_FINISH_TOOL = Tool[AbandonParams, ToolUseCountMetadata](
    name=ABANDON_TOOL,
    description="Give up on a task that cannot be completed, with a brief reason. Not for difficult tasks.",
    parameters=AbandonParams,
    executor=lambda params: ToolResult(content=params.reason, metadata=ToolUseCountMetadata()),
)


class ModalSandboxCodeExecToolProvider(CodeExecToolProvider):
    """Stirrup code execution in an offline Modal Sandbox rooted at /home/user."""

    def __init__(self, *, image: modal.Image, inputs: modal.Volume, inputs_root: str, shell_timeout: int) -> None:
        super().__init__(shell_timeout=shell_timeout)
        self._image, self._inputs, self._inputs_root = image, inputs, inputs_root
        self._sb: modal.Sandbox | None = None

    async def __aenter__(self):
        app = await modal.App.lookup.aio(SANDBOX_APP, create_if_missing=True)
        self._sb = await modal.Sandbox.create.aio(
            app=app, image=self._image, volumes={INPUTS_MOUNT: self._inputs},
            block_network=True, timeout=SANDBOX_LIFETIME_SEC, workdir=HOME,
            cpu=SANDBOX_CPU, memory=SANDBOX_MEMORY_MB,
        )
        src = shlex.quote(f"{INPUTS_MOUNT}/{self._inputs_root}/source_files")
        setup = (
            f"cp -r {src}/shared {HOME}/shared && cp -r {src}/week {HOME}/week"
            f" && chown -R user:user {HOME} && chown -R root:root {HOME}/shared {HOME}/week"
            f" && chmod -R a-w {HOME}/shared {HOME}/week"
        )
        result = await self._exec(["bash", "-c", setup], timeout=600)
        if result.exit_code != 0:
            raise RuntimeError(f"Briefcase sandbox setup failed: {result.stderr[-2000:]}")
        return self.get_code_exec_tool()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._sb is not None:
            await self._sb.terminate.aio()
            self._sb = None

    async def _exec(self, argv: list[str], *, timeout: int, stdin: bytes | None = None) -> CommandResult:
        if self._sb is None:
            raise RuntimeError("Modal sandbox not started")
        # Bytes, not text: a command printing binary must not crash the agent loop.
        proc = await self._sb.exec.aio(*argv, workdir=HOME, timeout=timeout, text=False)
        if stdin is not None:
            proc.stdin.write(stdin)
            proc.stdin.write_eof()
            await proc.stdin.drain.aio()

        async def collect() -> tuple[str, str, int]:
            out, err = await asyncio.gather(proc.stdout.read.aio(), proc.stderr.read.aio())
            code = await proc.wait.aio()
            return out.decode(errors="replace"), err.decode(errors="replace"), code

        try:
            stdout, stderr, code = await asyncio.wait_for(collect(), timeout + EXEC_GRACE_SEC)
        except TimeoutError:
            return CommandResult(exit_code=1, stdout="", stderr=f"command exceeded {timeout}s", error_kind="timeout")
        return CommandResult(exit_code=code, stdout=stdout, stderr=stderr)

    def _abs(self, path: str) -> str:
        return str(PurePosixPath(HOME) / path)

    async def run_command(self, cmd: str, *, timeout: int | None = None) -> CommandResult:
        return await self._exec(["runuser", "-u", "user", "--", "bash", "-c", cmd], timeout=timeout or self._shell_timeout)

    async def read_file_bytes(self, path: str) -> bytes:
        result = await self._exec(["base64", "-w0", "--", self._abs(path)], timeout=300)
        if result.exit_code != 0:
            raise FileNotFoundError(path)
        return base64.b64decode(result.stdout)

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        target = shlex.quote(self._abs(path))
        script = f"mkdir -p \"$(dirname {target})\" && base64 -d > {target} && chown user:user {target}"
        result = await self._exec(["bash", "-c", script], timeout=300, stdin=base64.b64encode(content))
        if result.exit_code != 0:
            raise RuntimeError(f"write {path} failed: {result.stderr[-500:]}")

    async def file_exists(self, path: str) -> bool:
        return (await self._exec(["test", "-f", self._abs(path)], timeout=60)).exit_code == 0

    async def is_directory(self, path: str) -> bool:
        return (await self._exec(["test", "-d", self._abs(path)], timeout=60)).exit_code == 0

    async def list_files(self, path: str) -> list[str]:
        result = await self._exec(["find", self._abs(path), "-type", "f", "-printf", "%P\\n"], timeout=120)
        return [line for line in result.stdout.splitlines() if line] if result.exit_code == 0 else []

    def output_source_roots(self) -> tuple[OutputSourceRoot, ...]:
        return (OutputSourceRoot(path=HOME),)

    async def view_image(self, path: str) -> ImageContentBlock:
        if not path.lower().endswith((".png", ".jpg", ".jpeg")):
            raise ValueError(f"Unsupported image type for `{path}`. Only .png, .jpg, or .jpeg are allowed.")
        return ImageContentBlock(data=await self.read_file_bytes(path))


async def run_task(
    root: Path,
    task: dict,
    *,
    out_dir: Path,
    image: modal.Image,
    inputs: modal.Volume,
    inputs_root: str,
    served_model: str,
    base_url: str,
    api_key: str,
    context_window_tokens: int,
    max_output_tokens: int,
    vision: bool,
) -> dict:
    """One Briefcase task; deliverables the finish call names land in ``out_dir``."""
    client = ChatCompletionsClient(
        model=served_model, max_tokens=max_output_tokens, context_window_tokens=context_window_tokens,
        base_url=base_url, api_key=api_key, kwargs={"temperature": 0.0},
    )
    tools = [ModalSandboxCodeExecToolProvider(
        image=image, inputs=inputs, inputs_root=inputs_root, shell_timeout=SHELL_TIMEOUT_SEC,
    )]
    if vision:
        tools.append(ViewImageToolProvider())
    agent = Agent(
        client=client, name="briefcase", max_turns=MAX_TURNS, system_prompt=system_prompt(root),
        tools=tools, finish_tool=[SIMPLE_FINISH_TOOL, ABANDON_FINISH_TOOL],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    async with agent.session(output_dir=out_dir) as session:
        finish, history, metadata = await session.run(task_prompt(root, task))
    transcript = [[m.model_dump(mode="json") for m in group] for group in history]
    (out_dir.parent / f"{task['task_id']}_transcript.json").write_text(json.dumps(transcript, default=str))
    return {
        "task_id": task["task_id"],
        "finished": finish is not None,
        "finish": finish.model_dump(mode="json") if finish is not None else None,
        "submitted": sorted(p.name for p in out_dir.iterdir() if p.is_file()),
    }
