"""Claude Code-style agent traces (event JSONL) → Halo ``messages`` rows.

Hub agent-trace datasets such as ``choucsan/mimo-claude-code-traces-1k`` and
``jedisct1/security-audits`` store one session per ``.jsonl`` file and one *event* per line
(``type`` = user / assistant / system / mode / last-prompt …, linked by ``parentUuid``).
``datasets.load_dataset`` cannot read them as a table, so this module downloads the files with
``huggingface_hub`` and folds each session into one chat row.

Rendering (the catalog Ministral jinja only accepts system / user / assistant roles):

- assistant turn = ``<think>…</think>`` (optional) + text + one
  ``<tool_call>{"name": …, "arguments": …}</tool_call>`` block per ``tool_use``
- tool results    = a **user** turn of ``<tool_response name=… is_error=…>…</tool_response>``
  blocks, so the loss mask (``assistant_message_template``) never trains on tool output
- consecutive same-role events are merged; sidechain (sub-agent) and meta events are dropped;
  trailing non-assistant turns are trimmed so every row ends on an assistant turn.

Used by ``convert.py`` for catalog entries with ``train.format: claude_code_events``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

FORMAT = "claude_code_events"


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


def events_to_messages(
    events: Iterable[dict], opts: RenderOptions = RenderOptions()
) -> tuple[list[dict[str, str]], SessionStats]:
    """Fold one session's events into ``[{role, content}, …]``. Returns ([], stats) if unusable."""
    stats = SessionStats()
    turns: list[tuple[str, str]] = []
    tool_names_by_id: dict[str, str] = {}

    def push(role: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if turns and turns[-1][0] == role:
            turns[-1] = (role, f"{turns[-1][1]}\n\n{text}")
        else:
            turns.append((role, text))

    for ev in events:
        if not isinstance(ev, dict) or ev.get("isSidechain") or ev.get("isMeta"):
            continue
        etype = ev.get("type")
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}

        if etype == "system":
            # swival-style harness prompt lives at top-level ``content``; Claude Code
            # ``system`` events (summaries, hooks) are metadata and carry no content.
            if isinstance(ev.get("content"), str) and not turns:
                push("system", ev["content"])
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
                    stats.n_tool_calls += 1
                    stats.tool_names[name] = stats.tool_names.get(name, 0) + 1
                    call = {"name": name, "arguments": _tool_args(block.get("input"))}
                    parts.append(f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>")
            if parts:
                stats.n_assistant_turns += 1
                push("assistant", "\n".join(parts))
            continue

        if etype == "user":
            content = msg.get("content")
            if isinstance(content, str):
                push("user", content)
                continue
            if not isinstance(content, list):
                continue
            parts = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    is_error = bool(block.get("is_error"))
                    stats.n_tool_errors += int(is_error)
                    body, cut = _truncate(_block_text(block.get("content")), opts.max_tool_result_chars)
                    stats.n_truncated_results += int(cut)
                    name = tool_names_by_id.get(str(block.get("tool_use_id")), "tool")
                    parts.append(
                        f'<tool_response name="{name}" is_error="{str(is_error).lower()}">\n'
                        f"{body}\n</tool_response>"
                    )
                elif block.get("type") == "text":
                    parts.append(block.get("text") or "")
            push("user", "\n".join(parts))
            continue
        # mode / permission-mode / last-prompt / summary: metadata only.

    while turns and turns[-1][0] != "assistant":
        turns.pop()
    roles = [r for r, _ in turns]
    if "user" not in roles or "assistant" not in roles:
        return [], stats
    messages = [{"role": r, "content": c} for r, c in turns]
    stats.total_chars = sum(len(c) for _, c in turns)
    if opts.max_total_chars and stats.total_chars > opts.max_total_chars:
        return [], stats
    return messages, stats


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
