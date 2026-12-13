"""Publish complete Halo training and evaluation runs to Trackio."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path
from statistics import mean

import modal
from ruamel.yaml import YAML

from posttrain.launch import _trackio_dir, adapter_from_config


@contextmanager
def project_writer(project):
    """Serialize Volume reload, snapshot replacement and commit across Modal apps."""
    writers = modal.Dict.from_name("halo-trackio-writers", create_if_missing=True)
    for _ in range(60):
        if writers.put(project, time.time(), skip_if_exists=True):
            break
        time.sleep(1)
    else:
        raise TimeoutError(f"Trackio writer busy for {project}. Check active writers before clearing a stale lock.")
    try:
        yield
    finally:
        writers.pop(project)


def check_database(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError(f"Invalid SQLite database: {path}")
        db.execute("SELECT run_name, metrics FROM metrics LIMIT 1")
        db.execute("SELECT run_name, config FROM configs LIMIT 1")


@contextmanager
def volume_snapshot(volume, directory, project):
    """Work off-volume so a failed publication leaves the previous database intact."""
    with project_writer(project), tempfile.TemporaryDirectory() as work:
        volume.reload()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{project}.db"
        scratch = Path(work) / target.name
        if target.exists():
            with closing(sqlite3.connect(target)) as src, closing(sqlite3.connect(scratch)) as dst:
                src.backup(dst)
        yield Path(work)
        check_database(scratch)
        with closing(sqlite3.connect(scratch)) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        if Path(f"{target}-wal").exists() and Path(f"{target}-wal").stat().st_size:
            raise RuntimeError(f"Uncheckpointed Trackio writes in {target}")
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as staged:
            staged.write(scratch.read_bytes())
        os.replace(staged.name, target)
        volume.commit()


def _bar(value):
    width = round(value * 16)
    return "█" * width + "░" * (16 - width) + f" {value:.2%}"


def _scores(metric, seeds):
    pairs = metric["per_seed"]
    if not seeds or len(set(seeds)) != len(seeds) or [p["seed"] for p in pairs] != seeds:
        raise ValueError("Unmatched evaluation seeds")
    for pair in pairs:
        if not math.isclose(pair["trained"] - pair["baseline"], pair["delta"], abs_tol=1e-12):
            raise ValueError("Inconsistent per-seed delta")
    for key in ("baseline", "trained", "delta"):
        score = metric[key + "_mean"]
        if not math.isfinite(score) or not math.isclose(mean(p[key] for p in pairs), score, abs_tol=1e-12):
            raise ValueError(f"Invalid {key} mean")
    return metric["baseline_mean"], metric["trained_mean"], metric["delta_mean"]


def comparison_logs(state):
    """Return one summary per stage. Tables retain the original per-seed measurements."""
    report = state["comparison"]
    train = state["results"]["train"]
    if report["schema"] != "halo-comparison/v1" or report["run_id"] != train["run_id"]:
        raise ValueError("Comparison does not identify this checkpoint")
    if report["experiment_id"] != state["experiment_id"] or train["exit_code"] != 0:
        raise ValueError("Invalid experiment or failed training run")
    methods = state["request"].get("methods") or [train["method"]]
    configs = state.get("training_configs") or [state["training_config"]]
    labels = [
        f"{method.replace('/', '_')}_{adapter_from_config(YAML(typ='safe').load(cfg))}"
        for method, cfg in zip(methods, configs, strict=True)
    ]
    tuned = "Tuned_" + "_".join(labels)
    stages = [("final", "Base", tuned, report)]
    if len(labels) > 1:
        first = "Tuned_" + labels[0]
        stages.extend(
            [
                ("intermediate", "Base", first, report["base_to_intermediate"]),
                ("incremental", first, tuned, report["intermediate_to_final"]),
            ]
        )
    digest = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:12]
    for stage, left, right, data in stages:
        rows, details, metrics = [], [], {}
        for task, result in data["tasks"].items():
            for key, metric in result["metrics"].items():
                base, trained, delta = _scores(metric, data["seeds"])
                prefix = f"{task}/v{result['version']}/{key}"
                metrics.update({f"{prefix}/{left}": base, f"{prefix}/{right}": trained, f"{prefix}/delta": delta})
                row = {
                    "Task": task,
                    "Version": result["version"],
                    "Metric": key,
                    "Task size": result["n"],
                    left: base,
                    right: trained,
                    "Delta": delta,
                }
                if key.split(",")[0].endswith(("accuracy", "faithfulness", "rate", "acc", "acc_norm")) and (
                    0 <= base <= 1 and 0 <= trained <= 1
                ):
                    row.update({"Before": _bar(base), "After": _bar(trained), "Delta (pp)": round(delta * 100, 4)})
                rows.append(row)
                details.extend({"Task": task, "Metric": key, **pair} for pair in metric["per_seed"])
        if stage == "final" and report.get("heldout_loss"):
            loss = report["heldout_loss"]
            metrics.update(
                {
                    "heldout/base_loss": loss["base"],
                    "heldout/tuned_loss": loss["trained"],
                    "heldout/loss_delta": loss["delta"],
                }
            )
        if not rows:
            raise ValueError("Empty benchmark comparison")
        metrics["benchmark/summary"] = {"_type": "trackio.table", "_value": rows}
        metrics["benchmark/seeds"] = {"_type": "trackio.table", "_value": details}
        config = {
            "source": "modal",
            "arm": "evaluation",
            "domain": train.get("domain"),
            "student": train.get("student_id"),
            "mode": right,
            "reference": left,
            "stage": stage,
            "experiment_id": state["experiment_id"],
            "training_run": train["run_id"],
            "seeds": data["seeds"],
            "limited": data["limited"],
            "status": "preview" if data["limited"] or len(data["seeds"]) < 3 else "experimental",
            "model_revision": data["settings"].get("model_revision"),
        }
        yield f"eval-{state['experiment_id']}-{stage}-{digest}", config, metrics


def publish_comparison(directory, project, state):
    """Replay a saved experiment without changing a previous comparison."""
    from trackio.sqlite_storage import SQLiteStorage  # noqa: PLC0415 — optional on the launcher host

    train = state["results"]["train"]
    if not state["request"].get("trackio") or (train.get("trackio") or {}).get("project") != project:
        return 0
    logs = list(comparison_logs(state))
    added = 0
    with _trackio_dir(directory):
        for name, config, metrics in logs:
            if SQLiteStorage.get_logs(project, name):
                continue
            SQLiteStorage.bulk_log(project, name, [metrics], steps=[0], config=config)
            added += 1
    return added
