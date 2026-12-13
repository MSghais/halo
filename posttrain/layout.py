"""Where the post-training workshop keeps its shared files and each track's own.

A checkout-relative path (``posttrain/tracks/<track>/configs/...``) means the same file
in a local checkout and in the Halo container, where the workshop is mounted at
``/workspace/posttrain`` and every command runs from ``/workspace``.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

POSTTRAIN_DIR = Path(__file__).resolve().parent
REPO_ROOT = POSTTRAIN_DIR.parent
TRACKS_DIR = POSTTRAIN_DIR / "tracks"
DATASETS_DIR = POSTTRAIN_DIR / "datasets"
HUB_DIR = POSTTRAIN_DIR / "hub"
CONTAINER_REPO_ROOT = "/workspace"
# What the Modal apps leave out of the posttrain/ mount: local envs, run logs, notes, caches.
CONTAINER_MOUNT_IGNORE = (
    ".env",
    ".env.*",
    "**/.env",
    "**/.env.*",
    ".venv",
    "runs",
    "trackio-halo",
    "trackio-modal",
    "docs",
    "resources",
    ".cursor",
    "small_train",
    "**/__pycache__",
    "*.pyc",
)
TRACK_ENV = "POSTTRAIN_TRACK"
GPUS_ENV = "POSTTRAIN_GPUS"


@dataclass(frozen=True)
class Track:
    """One post-training track: its manifest id, Halo image and GPU, and its files."""

    name: str
    track_id: str
    halo_image: str
    gpu: str
    memory: int | None = None
    gpus: int = 1

    @property
    def modal_gpu(self) -> str:
        """Modal's GPU request: ``H200`` for one, ``H200:8`` for eight."""
        return self.gpu if self.gpus == 1 else f"{self.gpu}:{self.gpus}"

    @property
    def dir(self) -> Path:
        return TRACKS_DIR / self.name

    @property
    def configs_dir(self) -> Path:
        return self.dir / "configs"

    @property
    def models_path(self) -> Path:
        return self.dir / "models.yaml"

    def config_path(self, config: str) -> Path:
        """Resolve ``config`` (checkout-relative, or relative to this track's configs/).

        A name without a suffix gets ``.yaml``. Raises FileNotFoundError on a miss.
        """
        raw = Path(config)
        if raw.suffix not in {".yaml", ".yml"}:
            raw = raw.with_suffix(".yaml")
        for candidate in (REPO_ROOT / raw, self.configs_dir / raw):
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"missing config {config!r} under {checkout_relative(self.configs_dir)}/")


def split_files(path: Path) -> list[Path]:
    """Only mount the metadata and declared shards of a saved train/test DatasetDict."""
    manifest = path / "dataset_dict.json"
    files = [manifest]
    if set(json.loads(manifest.read_text())["splits"]) != {"train", "test"}:
        raise ValueError(f"Expected train and test splits: {path}")
    for split in ("train", "test"):
        state = path / split / "state.json"
        files.extend([state, state.parent / "dataset_info.json"])
        shards = json.loads(state.read_text())["_data_files"]
        if not shards or any(not re.fullmatch(r"data-\d+-of-\d+\.arrow", item["filename"]) for item in shards):
            raise ValueError(f"Invalid dataset shards: {state}")
        files.extend(state.parent / item["filename"] for item in shards)
    if any(not item.is_file() or item.resolve() != item for item in files):
        raise ValueError(f"Missing or symlinked dataset input: {path}")
    return files


def training_files(track: Track, configs: str, *, root: Path | None = None) -> list[Path]:
    """The selected generated data files, including both stages of a stack."""
    root = root or REPO_ROOT
    files = set()
    for config in filter(None, configs.split(":")):
        recipe = yaml.safe_load(track.config_path(config).read_text())
        sources = recipe.get("dataset", [])
        for source in [sources] if isinstance(sources, str) else sources:
            if not isinstance(source, str) or not source.startswith("posttrain/datasets/out/"):
                continue
            path = root / source
            if path.resolve() != path:
                raise ValueError(f"Unsafe generated dataset path: {source}")
            if path.is_file() and path.suffix == ".jsonl":
                files.add(path)
            elif path.is_dir() and recipe.get("test_size") is None:
                files.update(split_files(path))
            else:
                raise ValueError(f"Expected generated JSONL or a fixed train/test split under datasets/out: {source}")
    return sorted(files)


def track_names() -> list[str]:
    return sorted(p.name for p in TRACKS_DIR.iterdir() if (p / "track.yaml").is_file())


def resolve_track_name(name: str | None = None) -> str:
    """Return ``name``, else $POSTTRAIN_TRACK, else the only track. Raises when ambiguous."""
    names = track_names()
    chosen = name or os.environ.get(TRACK_ENV)
    if chosen:
        if chosen not in names:
            raise ValueError(f"unknown track {chosen!r}; tracks/ holds {', '.join(names)}")
        return chosen
    if len(names) == 1:
        return names[0]
    raise ValueError(f"several tracks ({', '.join(names)}): pass --track or set {TRACK_ENV}")


def load_track(name: str | None = None, *, student: str | None = None, gpus: int = 1) -> Track:
    """The track's settings, with ``student``'s Modal GPU type and ``gpus`` of it (default one)."""
    if gpus < 1:
        raise ValueError(f"gpus must be a positive integer, got {gpus}")
    resolved = resolve_track_name(name)
    data = yaml.safe_load((TRACKS_DIR / resolved / "track.yaml").read_text(encoding="utf-8"))
    if student:
        models = yaml.safe_load((TRACKS_DIR / resolved / "models.yaml").read_text(encoding="utf-8"))
        data.update(models["students"][student].get("modal", {}))
    return Track(
        name=resolved,
        track_id=data["track_id"],
        halo_image=data["halo_image"],
        gpu=data["gpu"],
        memory=data.get("memory"),
        gpus=gpus,
    )


def checkout_relative(path: Path) -> str:
    """Posix path of ``path`` relative to the repository root."""
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def checkout_file(value: str) -> Path:
    """Local path of a checkout-relative or absolute path string."""
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def run_config_path(meta: dict) -> Path:
    """Config file a run's meta.json names: checkout-relative, or relative to its track's configs/."""
    config = meta["config"]
    if config.startswith("posttrain/"):
        return REPO_ROOT / config
    return load_track(meta.get("track")).configs_dir / config
