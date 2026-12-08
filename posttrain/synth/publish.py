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
) -> str:
    teacher_list = ", ".join(teachers) if teachers else "(none)"
    return (
        "---\n"
        "license: apache-2.0\n"
        "task_categories:\n"
        "- text-generation\n"
        "language:\n"
        "- en\n"
        "- fr\n"
        "tags:\n"
        "- halo-competition\n"
        "- synthetic\n"
        f"- {domain}\n"
        "---\n\n"
        f"# halo-synth-{domain}\n\n"
        "Synthetic SFT rows for the White Circle Halo Competition.\n\n"
        f"- Domain: `{domain}`\n"
        f"- Mode: `{mode}`\n"
        f"- Kept rows: {n_kept}\n"
        f"- Teachers: {teacher_list}\n"
        f"- Sources: {source_note}\n\n"
        "The `train` split is `data/train.jsonl` (chat `messages`). "
        "`sidecar.jsonl` records who wrote each attempt, including rejects.\n"
    )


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
    """Upload train (+ sidecar) and a dataset card. Raises when publish is on and HF_TOKEN is missing."""
    if not settings.enabled:
        return {"status": "skipped", "reason": "publish.enabled is false"}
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
    card = dataset_card(
        domain=domain, mode=mode, teachers=teachers, source_note=source_note, n_kept=n_kept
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
        commit_message=f"halo-synth {domain} train",
    )
    if settings.sidecar and sidecar_path.is_file():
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
        "url": f"https://huggingface.co/datasets/{repo_id}",
    }
