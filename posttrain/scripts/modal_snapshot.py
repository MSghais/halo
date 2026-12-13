"""Freeze Modal inputs without copying credentials, caches or unrelated exports."""

import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from posttrain.layout import (  # noqa: E402
    CONTAINER_MOUNT_IGNORE,
    DATASETS_DIR,
    POSTTRAIN_DIR,
    REPO_ROOT,
    load_track,
    training_files,
)


def copy_input(source: Path, destination: Path) -> None:
    if source.resolve() != source or not source.is_file():
        raise ValueError(f"Expected a regular snapshot input: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def snapshot(root: Path, domain: str, exports: list[str]) -> None:
    if root.is_relative_to(POSTTRAIN_DIR):
        raise ValueError("Set TMPDIR outside posttrain/ for Modal snapshots")
    target = root / "posttrain"
    ignore = shutil.ignore_patterns(
        *CONTAINER_MOUNT_IGNORE, ".git", "__pycache__", "checkpoints", "outputs", "*.pem", "*.key", ".cache"
    )

    def excluded(directory: str, names: list[str]) -> set[str]:
        skip = ignore(directory, names)
        path = Path(directory)
        if path == DATASETS_DIR:
            skip.add("out")
        if path.name == "configs":
            skip.add("generated")
        return skip | {name for name in names if (path / name).is_symlink()}

    shutil.copytree(POSTTRAIN_DIR, target, ignore=excluded)
    # Qwen4 composes from the checkout's SFT examples.
    shutil.copytree(REPO_ROOT / "examples/sft", root / "examples/sft", ignore=excluded)
    # Composition validates synth exports and reads prepared-domain metadata.
    ready = f"datasets/out/ready/{domain}.yaml"
    if (POSTTRAIN_DIR / ready).is_file():
        exports.append(ready)
    for relative in exports:
        copy_input(POSTTRAIN_DIR / relative, target / relative)


def freeze_data() -> None:
    checkout = Path(os.environ["POSTTRAIN_LOCAL_DIR"]).parent
    for source in training_files(load_track(), os.environ["POSTTRAIN_MOUNT_CONFIGS"], root=checkout):
        destination = REPO_ROOT / source.relative_to(checkout)
        if not destination.exists():  # Synth exports were frozen before composition.
            copy_input(source, destination)


if __name__ == "__main__":
    if sys.argv[1] == "--data":
        freeze_data()
    else:
        snapshot(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
