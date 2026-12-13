"""Agent traces → Halo ``messages`` rows, in one rendering for every trace source.

Two source shapes (``train.format`` in the catalog, names in ``catalog_lib.TRACE_FORMATS``):

- ``claude_code_events``: one session per Hub ``.jsonl`` file, one *event* per line (``type`` =
  user / assistant / system …, linked by ``parentUuid``), as Claude Code and Swival export them.
  ``datasets.load_dataset`` cannot read these as a table, so the files are downloaded with
  ``huggingface_hub`` and each session folds into one row (``events_to_messages``).
- ``tool_messages``: one trajectory per Hub row, a list of chat turns (``chat_to_messages``):
  OpenAI ``tool_calls`` / ``tool`` role, ShareGPT ``from``/``value``, or Toucan's
  ``tool_call`` / ``tool_response`` roles.

Rendering (the catalog Ministral jinja only accepts system / user / assistant roles):

- assistant turn = ``<think>…</think>`` (optional) + text + one
  ``<tool_call>{"name": …, "arguments": …}</tool_call>`` block per call
- tool results    = a **user** turn of ``<tool_response name=… is_error=…>…</tool_response>``
  blocks, so the loss mask (``assistant_message_template``) never trains on tool output
- consecutive same-role turns are merged; sidechain (sub-agent) and meta events are dropped;
  trailing non-assistant turns are trimmed so every row ends on an assistant turn.
"""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Chat-turn roles that mean the same thing under another name.
_ROLE_ALIASES = {
    "human": "user",
    "gpt": "assistant",
    "function": "tool",
    "observation": "tool",
    "tool_response": "tool",
}
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


@dataclass(frozen=True)
class RenderOptions:
    keep_thinking: bool = True
    # Per tool result; head+tail kept around a truncation marker. 0 = no truncation.
    max_tool_result_chars: int = 2000
    # Whole rendered session; longer sessions are skipped (not truncated). 0 = no limit.
    max_total_chars: int = 0


@dataclass
class SessionStats:
    n_assistant_turns: int = 0
    n_tool_calls: int = 0
    n_tool_errors: int = 0
    n_truncated_results: int = 0
    tool_names: dict[str, int] = field(default_factory=dict)
    teacher_models: set[str] = field(default_factory=set)
    total_chars: int = 0


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    if limit <= 0 or len(text) <= limit:
        return text, False
    head = limit * 2 // 3
    tail = limit - head
    dropped = len(text) - head - tail
    return f"{text[:head]}\n[... {dropped} chars truncated ...]\n{text[-tail:]}", True


def _block_text(content: Any) -> str:
    """Flatten a tool_result / user content payload (str or list of blocks) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text":
                    parts.append(block.get("text") or "")
                elif btype == "image":
                    parts.append("[image omitted]")
                else:
                    parts.append(json.dumps(block, ensure_ascii=False))
        return "\n".join(p for p in parts if p)
    return json.dumps(content, ensure_ascii=False)


def _tool_args(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def _parse_literal(text: str) -> Any:
    """JSON, else a Python literal (Toucan writes tool calls as dict reprs); raises ValueError."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def _tool_call_block(name: str, arguments: Any, stats: SessionStats) -> str:
    stats.n_tool_calls += 1
    stats.tool_names[name] = stats.tool_names.get(name, 0) + 1
    call = {"name": name, "arguments": _tool_args(arguments)}
    return f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>"


def _tool_response_block(
    name: str, body: str, is_error: bool, opts: RenderOptions, stats: SessionStats
) -> str:
    stats.n_tool_errors += int(is_error)
    body, cut = _truncate(body, opts.max_tool_result_chars)
    stats.n_truncated_results += int(cut)
    return (
        f'<tool_response name="{name}" is_error="{str(is_error).lower()}">\n'
        f"{body}\n</tool_response>"
    )


class _Turns:
    """Role-merged turn list that finishes into a trainable row or ``[]``."""

    def __init__(self) -> None:
        self.turns: list[tuple[str, str]] = []

    def push(self, role: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if self.turns and self.turns[-1][0] == role:
            self.turns[-1] = (role, f"{self.turns[-1][1]}\n\n{text}")
        else:
            self.turns.append((role, text))

    def finish(self, opts: RenderOptions, stats: SessionStats) -> list[dict[str, str]]:
        turns = self.turns
        while turns and turns[-1][0] != "assistant":
            turns.pop()
        roles = [r for r, _ in turns]
        if "user" not in roles or "assistant" not in roles:
            return []
        stats.total_chars = sum(len(c) for _, c in turns)
        if opts.max_total_chars and stats.total_chars > opts.max_total_chars:
            return []
        return [{"role": r, "content": c} for r, c in turns]


def events_to_messages(
    events: Iterable[dict], opts: RenderOptions = RenderOptions()
) -> tuple[list[dict[str, str]], SessionStats]:
    """Fold one session's events into ``[{role, content}, …]``. Returns ([], stats) if unusable."""
    stats = SessionStats()
    out = _Turns()
    tool_names_by_id: dict[str, str] = {}

    for ev in events:
        if not isinstance(ev, dict) or ev.get("isSidechain") or ev.get("isMeta"):
            continue
        etype = ev.get("type")
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}

        if etype == "system":
            # swival-style harness prompt lives at top-level ``content``; Claude Code
            # ``system`` events (summaries, hooks) are metadata and carry no content.
            if isinstance(ev.get("content"), str) and not out.turns:
                out.push("system", ev["content"])
            continue

        if etype == "assistant":
            if msg.get("model"):
                stats.teacher_models.add(str(msg["model"]))
            content = msg.get("content")
            blocks = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
            parts: list[str] = []
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "thinking":
                    if opts.keep_thinking and (block.get("thinking") or "").strip():
                        parts.append(f"<think>\n{block['thinking'].strip()}\n</think>")
                elif btype == "text":
                    if (block.get("text") or "").strip():
                        parts.append(block["text"].strip())
                elif btype == "tool_use":
                    name = str(block.get("name") or "tool")
                    if block.get("id"):
                        tool_names_by_id[str(block["id"])] = name
                    parts.append(_tool_call_block(name, block.get("input"), stats))
            if parts:
                stats.n_assistant_turns += 1
                out.push("assistant", "\n".join(parts))
            continue

        if etype == "user":
            content = msg.get("content")
            if isinstance(content, str):
                out.push("user", content)
                continue
            if not isinstance(content, list):
                continue
            parts = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    name = tool_names_by_id.get(str(block.get("tool_use_id")), "tool")
                    parts.append(
                        _tool_response_block(
                            name,
                            _block_text(block.get("content")),
                            bool(block.get("is_error")),
                            opts,
                            stats,
                        )
                    )
                elif block.get("type") == "text":
                    parts.append(block.get("text") or "")
            out.push("user", "\n".join(parts))
            continue
        # mode / permission-mode / last-prompt / summary: metadata only.

    return out.finish(opts, stats), stats


def _tools_preamble(tools: list) -> str:
    """The tool list a ``tools`` column declares, as the system prompt shows it."""
    specs = [t.get("function", t) if isinstance(t, dict) else t for t in tools]
    return "Available tools:\n" + json.dumps(specs, ensure_ascii=False)


def chat_to_messages(
    turns: list[dict],
    opts: RenderOptions = RenderOptions(),
    *,
    tools: list | None = None,
) -> tuple[list[dict[str, str]], SessionStats]:
    """Render one trajectory of chat turns into ``[{role, content}, …]``; ([], stats) if unusable.

    ``tools`` (a row's declared tool schemas) is appended to the system prompt. Raises
    ValueError on a role outside system / user / assistant / tool / tool_call and their aliases.
    """
    stats = SessionStats()
    out = _Turns()
    tool_names_by_id: dict[str, str] = {}
    # Calls with no id, answered in order by results that carry no name or id (Toucan).
    unanswered: list[str] = []
    if tools:
        out.push("system", _tools_preamble(tools))

    for turn in turns:
        raw_role = str(turn.get("role") or turn.get("from") or "")
        role = _ROLE_ALIASES.get(raw_role, raw_role)
        text = _block_text(turn.get("content", turn.get("value")))

        if role in ("system", "user"):
            if role == "system" and out.turns and out.turns[0][0] == "system" and tools:
                # Row system prompt first, declared tool list after it.
                out.turns[0] = ("system", f"{text.strip()}\n\n{out.turns[0][1]}")
            else:
                out.push(role, text)
        elif role == "assistant":
            parts: list[str] = []
            reasoning = turn.get("reasoning_content") or turn.get("reasoning")
            if opts.keep_thinking and isinstance(reasoning, str) and reasoning.strip():
                parts.append(f"<think>\n{reasoning.strip()}\n</think>")
            if not opts.keep_thinking:
                text = _THINK_RE.sub("", text)
            if text.strip():
                parts.append(text.strip())
            for call in turn.get("tool_calls") or []:
                fn = call.get("function") or call
                name = str(fn.get("name") or "tool")
                if call.get("id"):
                    tool_names_by_id[str(call["id"])] = name
                else:
                    unanswered.append(name)
                parts.append(_tool_call_block(name, fn.get("arguments"), stats))
            if parts:
                stats.n_assistant_turns += 1
                out.push("assistant", "\n".join(parts))
        elif role == "tool_call":
            call = _parse_literal(text)
            name = str(call.get("name") or "tool")
            unanswered.append(name)
            out.push("assistant", _tool_call_block(name, call.get("arguments"), stats))
        elif role == "tool":
            if text.lstrip().startswith("<tool_response"):
                out.push("user", text)
                continue
            name = turn.get("name") or tool_names_by_id.get(str(turn.get("tool_call_id")))
            if not name and unanswered:
                name = unanswered.pop(0)
            name = str(name or "tool")
            out.push("user", _tool_response_block(name, text, bool(turn.get("is_error")), opts, stats))
        else:
            raise ValueError(f"unknown chat role {raw_role!r}")

    return out.finish(opts, stats), stats


def read_events(path: Path) -> list[dict]:
    events: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def heldout_bucket(name: str, frac: float) -> bool:
    """Deterministic per-file held-out assignment (stable across runs and machines).

    Salted so it is independent of the unsalted path hash ``resolve_hub_files`` orders by:
    with one hash, a first-n sample would be exactly the files this puts in held-out.
    """
    if frac <= 0:
        return False
    h = int(hashlib.sha256(f"heldout:{name}".encode()).hexdigest()[:8], 16)
    return (h / 0xFFFFFFFF) < frac


def resolve_hub_files(
    repo_id: str,
    *,
    patterns: list[str],
    n: int | None,
    revision: str | None,
) -> tuple[list[str], str]:
    """List matching session files and the resolved commit sha.

    Files are ordered by a hash of their path, so a first-n sample spans every category
    folder instead of the alphabetically first one, and stays the same between runs.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    sha = api.dataset_info(repo_id, revision=revision).sha
    files = sorted(
        (
            f
            for f in api.list_repo_files(repo_id, repo_type="dataset", revision=sha)
            if f.endswith(".jsonl") and any(fnmatch.fnmatch(f, p) for p in patterns)
        ),
        key=lambda f: hashlib.sha256(f.encode("utf-8")).hexdigest(),
    )
    if n is not None:
        files = files[:n]
    return files, sha


def download_file(repo_id: str, filename: str, *, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, filename, repo_type="dataset", revision=revision))
