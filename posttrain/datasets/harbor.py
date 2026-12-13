"""Harbor inventory helpers: admissible-row filters and archive readers.

UltraTerminal / UltraCyber Hub rows point at task bundles. The instruction is the
question; the solution stays out of default training seeds.
"""

from __future__ import annotations

import json
import tarfile
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from huggingface_hub import hf_hub_download, list_repo_files

HELD_OUT_USAGE = frozenset({"quarantine_only", "held_out_eval"})
HELD_OUT_POOLS = frozenset({"dev_panel_100"})
NON_TRAIN_SPLITS = frozenset({"validation", "dev_100", "test", "eval", "evaluation", "valid"})
# Crash-reproduction tasks ask for a triggering input. Template seeds stay on repair text.
VULN_REPRODUCTION_POOLS = frozenset({"vuln_reproduction_triage"})
HARBOR_BUNDLE = "harbor_bundle"

_SOLUTION_EXTS = frozenset({".patch", ".diff", ".md", ".sh"})


def record_excludes_train(record: Mapping[str, Any]) -> bool:
    if record.get("training_admissible") is False:
        return True
    if str(record.get("usage") or "") in HELD_OUT_USAGE:
        return True
    if str(record.get("pool") or "") in HELD_OUT_POOLS:
        return True
    inner = str(record.get("split") or "").strip()
    return bool(inner) and inner in NON_TRAIN_SPLITS


def row_excluded_from_train(row: Mapping[str, Any]) -> bool:
    """True for quarantine, held-out, or non-train rows inside a Harbor inventory split."""
    if str(row.get("usage") or "") in HELD_OUT_USAGE:
        return True
    if str(row.get("pool") or "") in HELD_OUT_POOLS:
        return True
    if row.get("training_admissible") is False:
        return True
    column_split = str(row.get("split") or "").strip()
    if column_split in NON_TRAIN_SPLITS:
        return True
    if str(row.get("pool") or "") in VULN_REPRODUCTION_POOLS:
        return True
    raw_json = row.get("source_record_json")
    if not isinstance(raw_json, str) or not raw_json.strip():
        return False
    try:
        record = json.loads(raw_json)
    except json.JSONDecodeError:
        return False
    return isinstance(record, dict) and record_excludes_train(record)


def _regular_files(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    return [
        member
        for member in archive.getmembers()
        if member.isfile() and not member.issym() and not member.islnk()
    ]


def _read_member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str | None:
    handle = archive.extractfile(member)
    if handle is None:
        return None
    return handle.read().decode("utf-8", "replace").strip()


def read_harbor_instruction(archive: tarfile.TarFile) -> str | None:
    """Text of ``instruction.md`` in a Harbor archive.

    Symlinks are ignored so a link named ``instruction.md`` cannot stand in for
    ``solution/``.
    """
    members = [
        member
        for member in _regular_files(archive)
        if PurePosixPath(member.name).name == "instruction.md"
    ]
    if not members:
        return None
    member = min(members, key=lambda item: len(item.name))
    return _read_member(archive, member)


def _under_solution(path: PurePosixPath) -> bool:
    parts = path.parts
    return "solution" in parts and "tests" not in parts


def _solution_candidates(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    out: list[tarfile.TarInfo] = []
    for member in _regular_files(archive):
        path = PurePosixPath(member.name)
        if path.name == "instruction.md":
            continue
        if not _under_solution(path):
            continue
        if path.suffix.casefold() not in _SOLUTION_EXTS and path.name != "solve.sh":
            continue
        out.append(member)
    return out


def read_harbor_solution(archive: tarfile.TarFile) -> str | None:
    """Text of one regular file under ``solution/``.

    Prefers ``solve.sh``. Otherwise keeps the single ``.patch`` / ``.diff`` /
    ``.md`` / ``.sh`` under ``solution/``. Zero or several candidates return None.
    Symlinks, ``tests/``, and ``instruction.md`` are ignored.
    """
    candidates = _solution_candidates(archive)
    if not candidates:
        return None
    by_name = {PurePosixPath(member.name).name: member for member in candidates}
    if "solve.sh" in by_name:
        return _read_member(archive, by_name["solve.sh"])
    if len(candidates) != 1:
        return None
    return _read_member(archive, candidates[0])


def build_harbor_bundle_reader(
    dataset: str,
    revision: str | None,
    *,
    log: Callable[[str], None] | None = None,
    read_solution: bool = False,
) -> Callable[[str], str | None]:
    """Read ``tasks_new/<task_id>.tar.gz`` from a dataset repo. Missing ids return None."""
    names: set[str] | None = None
    emit = log or (lambda _msg: None)

    def read(task_id: str) -> str | None:
        nonlocal names
        if names is None:
            files = list_repo_files(dataset, repo_type="dataset", revision=revision)
            names = {
                Path(path).name.removesuffix(".tar.gz")
                for path in files
                if path.startswith("tasks_new/") and path.endswith(".tar.gz")
            }
            emit(f"harbor bundles: {len(names)} archives in tasks_new; other index rows are skipped")
        if task_id not in names:
            return None
        path = hf_hub_download(
            dataset,
            f"tasks_new/{task_id}.tar.gz",
            repo_type="dataset",
            revision=revision,
        )
        with tarfile.open(path) as archive:
            text = read_harbor_solution(archive) if read_solution else read_harbor_instruction(archive)
        if not text:
            kind = "solution" if read_solution else "instruction.md"
            emit(f"harbor {task_id}: archive has no usable {kind}")
        return text

    return read
