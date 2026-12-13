"""The `halo launch` command line the workshop runs, in the local container and on Modal.

Also owns a run's arm name and the Trackio copy of its YAML.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Iterator, Mapping, Sequence, TextIO

from ruamel.yaml import YAML

RUNS_REMOTE = "/runs"
SHARED_TRACKIO_DIR = f"{RUNS_REMOTE}/trackio"
TRACKIO_RUN_MODES = ("stable", "unique")
_VARIANT_RE = re.compile(r"[a-z0-9][a-z0-9.-]*")
_PROGRESS_ECHO_INTERVAL_SEC = 1.0


def build_halo_argv(
    method: str,
    config: str,
    *,
    dry_run: bool = False,
    nproc: int = 1,
    output_dir: str | None = None,
    report_to_none: bool = False,
    max_steps: int | None = None,
    overrides: Sequence[str] = (),
) -> list[str]:
    """Return the argv for ``halo launch``; ``config`` is checkout-relative, run from the repo root."""
    cmd: list[str] = ["halo", "launch"]
    if dry_run:
        cmd.append("--dry_run")
    cmd.extend([method, config])
    if nproc > 1:
        cmd.extend(["-n", str(nproc)])
    if output_dir:
        cmd.append(f"--output_dir={output_dir}")
    if report_to_none:
        cmd.append("--report_to=none")
    if max_steps is not None and max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    for item in overrides:
        item = item.strip()
        if item:
            cmd.append(item if item.startswith("--") else f"--{item}")
    return cmd


def run_logged(
    cmd: Sequence[str],
    log_path: Path,
    *,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    echo: TextIO | None = None,
    clock: Callable[[], float] | None = None,
    progress_interval_sec: float = _PROGRESS_ECHO_INTERVAL_SEC,
) -> int:
    """Run ``cmd``, append raw stdout/stderr to ``log_path``, and echo lines to ``echo``.

    A pipe is not a terminal, so tqdm updates with ``\\r`` and no newline. Those updates
    become one log line at most once per ``progress_interval_sec``. Real ``\\n`` lines
    (Trainer metrics, traceback) always echo. ``log_path`` keeps the original ``\\r`` bytes.
    Sets ``PYTHONUNBUFFERED=1`` so Trainer lines flush. Returns the child's exit code.
    """
    out = echo if echo is not None else sys.stdout
    now = clock if clock is not None else time.monotonic
    child_env = dict(env if env is not None else os.environ)
    child_env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("ab") as log_f:
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            env=child_env,
        )
        assert proc.stdout is not None
        try:
            _stream_child(proc.stdout, log_f, out, now, progress_interval_sec)
        finally:
            proc.stdout.close()
        return proc.wait()


def _stream_child(
    pipe: BinaryIO,
    log_f: BinaryIO,
    echo: TextIO,
    clock: Callable[[], float],
    progress_interval_sec: float,
) -> None:
    """Copy raw bytes to ``log_f``; echo newline lines always and ``\\r`` updates on a throttle."""
    pending = bytearray()
    last_progress = float("-inf")
    while True:
        chunk = pipe.read(4096)
        if not chunk:
            break
        log_f.write(chunk)
        log_f.flush()
        pending.extend(chunk)
        last_progress = _emit_pending(
            pending, echo, clock, progress_interval_sec, last_progress, final=False
        )
    if pending:
        _emit_pending(pending, echo, clock, progress_interval_sec, last_progress, final=True)


def _emit_pending(
    pending: bytearray,
    echo: TextIO,
    clock: Callable[[], float],
    progress_interval_sec: float,
    last_progress: float,
    *,
    final: bool,
) -> float:
    """Drain complete ``\\n`` / ``\\r`` segments from ``pending``; return updated last progress time."""
    while True:
        nl = pending.find(b"\n")
        cr = pending.find(b"\r")
        if nl < 0 and cr < 0:
            if final and pending:
                _write_echo_line(echo, bytes(pending))
                pending.clear()
            return last_progress
        if nl >= 0 and (cr < 0 or nl <= cr):
            line = bytes(pending[: nl + 1])
            del pending[: nl + 1]
            _write_echo_line(echo, line)
            continue
        # Carriage return without a preceding newline: tqdm-style progress update.
        line = bytes(pending[: cr + 1])
        del pending[: cr + 1]
        t = clock()
        if t - last_progress >= progress_interval_sec:
            _write_echo_line(echo, line.rstrip(b"\r") + b"\n")
            last_progress = t


def _write_echo_line(echo: TextIO, raw: bytes) -> None:
    text = raw.decode("utf-8", errors="replace")
    echo.write(text if text.endswith("\n") else text + "\n")
    echo.flush()


def resolve_arm(config_stem: str, variant: str, overrides: Sequence[str]) -> str:
    """Arm name: the config stem, plus ``__<variant>`` when launch overrides change the recipe.

    Raises ValueError when overrides come without a variant, which would file two recipes
    under one arm, or when the variant is not lowercase ``[a-z0-9.-]``.
    """
    if not variant:
        if any(item.strip() for item in overrides):
            raise ValueError(
                "overrides change the recipe, so this run is its own arm: "
                "name it with --variant (e.g. --variant lr5e-5)"
            )
        return config_stem
    if not _VARIANT_RE.fullmatch(variant):
        raise ValueError(f"--variant {variant!r}: use lowercase letters, digits, '.' and '-'")
    return f"{config_stem}__{variant}"


def filesystem_run_id(arm: str) -> str:
    """Artifact dir id: ``<arm>@<UTC stamp>`` so parallel launches never share a folder."""
    return f"{arm}@{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"


def hub_slug(*parts: str) -> str:
    """Hub-safe repo name (max 96 chars, no '--' or '..')."""
    raw = "-".join(part for part in parts if part)
    name = re.sub(r"[^a-z0-9._-]+", "-", raw.lower())
    name = re.sub(r"([-.])[-.]+", r"\1", name)
    return name[:96].strip("-._")


def adapter_from_config(cfg: dict | None) -> str:
    """``lora``, ``qlora``, or ``full`` from a frozen Halo recipe."""
    if not isinstance(cfg, dict) or not cfg.get("use_peft", False):
        return "full"
    if cfg.get("load_in_4bit") or cfg.get("load_in_8bit"):
        return "qlora"
    return "lora"


def _method_slug(method: str) -> str:
    return str(method).replace("/", "-")


def hub_repo_name(meta: dict, *, config: dict | None = None, stages: Sequence[dict] | None = None) -> str:
    """Hub repo slug: ``<student>-<domain>[-<method>-<adapter>…]``, else ``halo-<run id>``.

    Pass ``config`` for a single-stage run, or ``stages`` as ordered
    ``{method, config|adapter}`` dicts for a chain. Without a method, the slug
    stays ``<student>-<domain>``. A synth data source, then a budget preset, append their names.
    """
    student = str(meta.get("student_id") or "").strip()
    domain = str(meta.get("domain") or "").strip()
    if not (student and domain):
        return hub_slug(f"halo-{meta['run_id']}")
    parts: list[str] = [student, domain]
    if stages:
        for stage in stages:
            method = str(stage.get("method") or "").strip()
            if not method:
                continue
            stage_cfg = stage.get("config") if isinstance(stage.get("config"), dict) else None
            adapter = str(stage.get("adapter") or "").strip() or adapter_from_config(stage_cfg)
            parts.extend([_method_slug(method), adapter])
    else:
        method = str(meta.get("method") or "").strip()
        if method:
            adapter = str(meta.get("adapter") or "").strip() or adapter_from_config(config)
            parts.extend([_method_slug(method), adapter])
    name = hub_slug(*parts)
    suffixes = [str(meta[key]) for key in ("data_source", "budget_preset") if meta.get(key)]
    if suffixes:
        suffix = "-" + hub_slug(*suffixes)
        if len(suffix) >= 96:
            raise ValueError("data source and budget preset leave no room for a Hub repo name")
        name = name[:96 - len(suffix)].rstrip("-._") + suffix
    return name


def trackio_run_name(arm: str, *, mode: str = "stable", run_id: str | None = None) -> str:
    """Trackio sidebar name: Halo ``arm`` when stable, stamped ``run_id`` when unique."""
    if mode not in TRACKIO_RUN_MODES:
        raise ValueError(f"trackio_run must be one of {TRACKIO_RUN_MODES}, got {mode!r}")
    if mode == "unique":
        return run_id or filesystem_run_id(arm)
    return arm


def replace_trackio_runs(project: str, names: Sequence[str], *, trackio_dir: Path | None = None) -> None:
    """Delete prior Trackio runs. Missing names are ignored. Optional ``trackio_dir`` retargets the DB."""
    from contextlib import nullcontext

    ctx = _trackio_dir(trackio_dir) if trackio_dir is not None else nullcontext()
    with ctx:
        try:
            from trackio.sqlite_storage import SQLiteStorage
        except ImportError:
            return
        for name in names:
            if not name:
                continue
            try:
                SQLiteStorage.delete_run(project, name)
            except Exception:  # noqa: BLE001 — replace is best-effort before a fresh log
                continue


def write_trackio_config(config: Path, dest: Path, *, project: str, run_name: str) -> None:
    """Write ``config`` to ``dest`` with Trackio logging on, local only.

    ``report_to`` is a list field Halo takes only from YAML, hence a copy rather than a CLI
    override. Round-trips with ruamel (YAML 1.2, as Halo reads it) so other values parse
    the same; ``trackio_static_space_id: false`` keeps the callback from creating a Space.
    ``enable_efficiency_metrics: true`` turns on Halo's EfficiencyCallback for the copy.
    """
    yaml = YAML()
    data = yaml.load(config)
    data["report_to"] = "trackio"
    data["project"] = project
    data["run_name"] = run_name
    data["trackio_static_space_id"] = False
    # Halo EfficiencyCallback → tokens/s, step time, peak memory on the Trackio run.
    data["enable_efficiency_metrics"] = True
    dest.parent.mkdir(parents=True, exist_ok=True)
    yaml.dump(data, dest)


@contextmanager
def _trackio_dir(directory: Path) -> Iterator[Path]:
    """Point Trackio's module-level ``TRACKIO_DIR`` at ``directory`` for the block."""
    import trackio.sqlite_storage as store

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    previous = store.TRACKIO_DIR
    store.TRACKIO_DIR = directory
    try:
        yield directory
    finally:
        store.TRACKIO_DIR = previous


def _merge_trackio_config(existing: dict | None, updates: dict) -> dict:
    merged = dict(existing or {})
    for key, value in updates.items():
        if value is not None:
            merged[key] = value
    return merged


def _stamp_trackio_config_sql(db_path: Path, run_name: str, updates: dict) -> dict | None:
    """Merge ``updates`` into the run's configs row. Returns the merged config, or None."""
    if not db_path.is_file() or not updates:
        return None
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(configs)")}
        if "config" not in cols:
            return None
        row = conn.execute(
            "SELECT * FROM configs WHERE run_name = ? ORDER BY id DESC LIMIT 1",
            (run_name,),
        ).fetchone()
        if row is None and "run_id" in cols:
            row = conn.execute(
                "SELECT * FROM configs WHERE run_id = ? ORDER BY id DESC LIMIT 1",
                (run_name,),
            ).fetchone()
        if row is None:
            return None
        try:
            existing = json.loads(row["config"])
        except (TypeError, json.JSONDecodeError):
            existing = {}
        if not isinstance(existing, dict):
            existing = {}
        merged = _merge_trackio_config(existing, updates)
        payload = json.dumps(merged)
        created = datetime.now(timezone.utc).isoformat()
        if "run_id" in cols:
            conn.execute(
                """
                INSERT OR REPLACE INTO configs (run_id, run_name, config, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (row["run_id"] if "run_id" in row.keys() else run_name, run_name, payload, created),
            )
        else:
            conn.execute(
                """
                INSERT OR REPLACE INTO configs (run_name, config, created_at)
                VALUES (?, ?, ?)
                """,
                (run_name, payload, created),
            )
        conn.commit()
        return merged
    finally:
        conn.close()


def publish_trackio_run(
    run_trackio_dir: Path,
    *,
    project: str,
    run_name: str,
    config_updates: dict,
    shared_trackio_dir: Path | str = SHARED_TRACKIO_DIR,
) -> dict | None:
    """Stamp domain keys on a per-run Trackio DB, then copy the run into the shared DB.

    The per-run directory stays the crash copy. The shared directory is what
    ``trackio show`` Group-by domain reads across Halo launches. A file lock keeps
    parallel jobs from committing over each other.
    """
    from trackio.sqlite_storage import SQLiteStorage

    run_trackio_dir = Path(run_trackio_dir)
    shared_trackio_dir = Path(shared_trackio_dir)
    if not run_trackio_dir.is_dir():
        return None

    with _trackio_dir(run_trackio_dir):
        db_path = SQLiteStorage.get_project_db_path(project)
        logs = SQLiteStorage.get_logs(project, run_name)
        existing = SQLiteStorage.get_run_config(project, run_name)
        if not logs:
            return None
        merged = _stamp_trackio_config_sql(db_path, run_name, config_updates)
        if merged is None:
            merged = _merge_trackio_config(existing, config_updates)

    shared_trackio_dir.mkdir(parents=True, exist_ok=True)
    lock_path = shared_trackio_dir / ".publish.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            with _trackio_dir(shared_trackio_dir):
                SQLiteStorage.init_db(project)
                if SQLiteStorage.get_run_config(project, run_name) is not None or SQLiteStorage.get_logs(
                    project, run_name
                ):
                    SQLiteStorage.delete_run(project, run_name)
                metrics_list = []
                steps = []
                timestamps = []
                for row in logs:
                    step = row.get("step")
                    ts = row.get("timestamp")
                    metrics = {
                        k: v
                        for k, v in row.items()
                        if k not in ("step", "timestamp", "run_name", "run_id")
                    }
                    metrics_list.append(metrics)
                    steps.append(step)
                    timestamps.append(
                        ts.isoformat() if hasattr(ts, "isoformat") else (ts or datetime.now(timezone.utc).isoformat())
                    )
                SQLiteStorage.bulk_log(
                    project,
                    run_name,
                    metrics_list,
                    steps=steps,
                    timestamps=timestamps,
                    config=merged,
                )
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    return merged


def _series_points(logs: list[dict], key: str) -> list[dict[str, float]]:
    points: list[dict[str, float]] = []
    for row in logs:
        value = row.get(key)
        step = row.get("step")
        if step is None or not isinstance(value, (int, float)) or value != value:
            continue
        if not isinstance(step, (int, float)) or step != step:
            continue
        points.append({"step": float(step), "value": float(value)})
    return points


def _last_finite(logs: list[dict], key: str) -> float | None:
    for row in reversed(logs):
        value = row.get(key)
        if isinstance(value, (int, float)) and value == value:
            return float(value)
    return None


def read_trackio_series(
    trackio_dir: Path,
    *,
    project: str,
    run_name: str,
) -> dict:
    """Loss curves and last efficiency figures from a run's Trackio SQLite.

    Read the SQLite file directly so the card also works without the training callback.
    """
    logs = []
    path = Path(trackio_dir) / f"{project}.db"
    if project and run_name and path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for step, raw in db.execute(
                "SELECT step, metrics FROM metrics WHERE run_name = ? ORDER BY step, id", (run_name,)
            ):
                row = json.loads(raw)
                row["step"] = row.get("train/global_step", step)
                for key in ("loss", "step_tokens_per_second", "training_peak_allocated_gb", "peak_allocated_gb"):
                    if f"train/{key}" in row:
                        row[key] = row[f"train/{key}"]
                if "eval/loss" in row:
                    row["eval_loss"] = row["eval/loss"]
                logs.append(row)
    return {
        "loss": _series_points(logs, "loss"),
        "eval_loss": _series_points(logs, "eval_loss"),
        "last_step_tokens_per_second": _last_finite(logs, "step_tokens_per_second"),
        "peak_allocated_gb": _last_finite(logs, "training_peak_allocated_gb")
        or _last_finite(logs, "peak_allocated_gb"),
    }
