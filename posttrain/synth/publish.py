"""Push a synth domain dataset to the Hugging Face Hub."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from posttrain.synth.config import PublishSettings


class HubApi(Protocol):
    def whoami(self) -> dict: ...

    def create_repo(self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool) -> Any: ...

    def upload_file(
        self,
        *,
        path_or_fileobj: str | Path,
        path_in_repo: str,
        repo_id: str,
        repo_type: str,
        commit_message: str,
    ) -> Any: ...


def default_repo_id(domain: str, *, repo: str, api: HubApi) -> str:
    if repo:
        return repo
    owner = api.whoami()["name"]
    return f"{owner}/halo-synth-{domain}"


def dataset_card(
    *,
    domain: str,
    mode: str,
    teachers: Sequence[str],
    source_note: str,
    n_kept: int,
    train_bytes: int = 0,
) -> str:
    teacher_list = ", ".join(f"`{t}`" for t in teachers) if teachers else "(none)"
    lang_block = "- en\n- fr\n" if domain in {"insurance", "banking", "health_docs", "admin", "utilities", "fr_regulated"} else "- en\n"
    pretty = f"Halo Synth {domain.replace('_', ' ').title()}"
    return (
        "---\n"
        f"pretty_name: {pretty}\n"
        "license: apache-2.0\n"
        "task_categories:\n"
        "- text-generation\n"
        "language:\n"
        f"{lang_block}"
        "tags:\n"
        "- halo-competition\n"
        "- synthetic\n"
        "- sft\n"
        f"- {domain}\n"
        "size_categories:\n"
        f"- {size_category(n_kept)}\n"
        "configs:\n"
        "- config_name: default\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/train.jsonl\n"
        "dataset_info:\n"
        "  features:\n"
        "  - name: id\n"
        "    dtype: string\n"
        "  - name: messages\n"
        "    list:\n"
        "    - name: content\n"
        "      dtype: string\n"
        "    - name: role\n"
        "      dtype: string\n"
        "  splits:\n"
        "  - name: train\n"
        f"    num_bytes: {max(0, int(train_bytes))}\n"
        f"    num_examples: {n_kept}\n"
        "---\n\n"
        f"# {pretty}\n\n"
        "Synthetic chat SFT rows for the "
        "[White Circle Halo Competition](https://whitecircle.com/halo/competition).\n\n"
        "Each row is a `messages` conversation (user + assistant). "
        "Assistant text keeps the teacher reasoning inside `content` "
        "(no separate `reasoning_content` field).\n\n"
        "## Generation\n\n"
        f"| Field | Value |\n"
        f"| --- | --- |\n"
        f"| Domain | `{domain}` |\n"
        f"| Mode | `{mode}` |\n"
        f"| Kept rows | {n_kept} |\n"
        f"| Teachers | {teacher_list} |\n"
        f"| Sources | {source_note} |\n\n"
        "## Files\n\n"
        "- `data/train.jsonl` — kept rows only (`id`, `messages`). This is the `train` split.\n"
        "- `sidecar.jsonl` — every attempt (kept and rejected), with teacher texts, checks, "
        "and source provenance. Useful for DPO pairs later; not a training split.\n\n"
        "## Load\n\n"
        "```python\n"
        "from datasets import load_dataset\n\n"
        f'ds = load_dataset("<org>/halo-synth-{domain}", split="train")\n'
        "print(ds[0][\"messages\"])\n"
        "```\n\n"
        "Replace `<org>` with your Hub namespace. "
        "Repos are **private by default**; use `--public` only when you intend to open them.\n"
    )


def size_category(n: int) -> str:
    if n < 1_000:
        return "n<1K"
    if n < 10_000:
        return "1K<n<10K"
    if n < 100_000:
        return "10K<n<100K"
    return "100K<n<1M"


def count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def publish_domain(
    *,
    domain: str,
    mode: str,
    train_path: Path,
    sidecar_path: Path,
    settings: PublishSettings,
    teachers: Sequence[str],
    source_note: str,
    n_kept: int,
    token: str | None = None,
    api: HubApi | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Upload train (+ sidecar) and a dataset card. Raises when publish is on and HF_TOKEN is missing.

    Skips the Hub push when there are no kept rows: an empty ``data/train.jsonl`` breaks the
    Dataset Viewer (``SplitsNotFoundError`` / ``StopIteration``).
    """
    if not settings.enabled:
        return {"status": "skipped", "reason": "publish.enabled is false"}
    rows = n_kept if n_kept > 0 else count_jsonl_rows(train_path)
    if rows < 1:
        return {
            "status": "skipped",
            "reason": "no kept rows — refusing to upload an empty train split (breaks the Hub viewer)",
        }
    env = env if env is not None else os.environ
    key = token or env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN")
    if not key:
        raise RuntimeError(
            "publish is enabled but HF_TOKEN is unset; "
            "files are on disk — set HF_TOKEN or pass --no-publish"
        )
    if api is None:
        from huggingface_hub import HfApi  # noqa: PLC0415 — optional until publish

        api = HfApi(token=key)
    repo_id = default_repo_id(domain, repo=settings.repo, api=api)
    api.create_repo(repo_id, repo_type="dataset", private=settings.private, exist_ok=True)
    _ensure_visibility(api, repo_id, private=settings.private)
    train_bytes = train_path.stat().st_size if train_path.is_file() else 0
    card = dataset_card(
        domain=domain,
        mode=mode,
        teachers=teachers,
        source_note=source_note,
        n_kept=rows,
        train_bytes=train_bytes,
    )
    readme = train_path.parent / "README.md"
    readme.write_text(card, encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(readme),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"halo-synth {domain} card",
    )
    api.upload_file(
        path_or_fileobj=str(train_path),
        path_in_repo="data/train.jsonl",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"halo-synth {domain} train ({rows} rows)",
    )
    if settings.sidecar and sidecar_path.is_file() and count_jsonl_rows(sidecar_path) > 0:
        api.upload_file(
            path_or_fileobj=str(sidecar_path),
            path_in_repo="sidecar.jsonl",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"halo-synth {domain} sidecar",
        )
    return {
        "status": "pushed",
        "repo_id": repo_id,
        "private": str(settings.private).lower(),
        "url": f"https://huggingface.co/datasets/{repo_id}",
    }


def _ensure_visibility(api: Any, repo_id: str, *, private: bool) -> None:
    """``create_repo(exist_ok=True)`` does not flip an existing repo; set visibility explicitly."""
    update = getattr(api, "update_repo_settings", None) or getattr(api, "update_repo_visibility", None)
    if update is None:
        return
    try:
        update(repo_id, private=private, repo_type="dataset")
    except TypeError:
        # Older huggingface_hub: update_repo_visibility(repo_id, private, repo_type=...)
        update(repo_id, private, repo_type="dataset")
