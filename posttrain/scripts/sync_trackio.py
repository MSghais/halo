"""Pull a Trackio project from Modal. Optionally replay saved Halo comparisons first."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from posttrain.tracking import check_database, project_writer, publish_comparison  # noqa: E402


def merge_snapshot(source: Path, target: Path):
    """Refresh remote runs transactionally, retaining runs present only on this machine."""
    check_database(source)
    if not target.exists():
        source.replace(target)
        return
    check_database(target)
    with closing(sqlite3.connect(target, timeout=30)) as db, db:
        db.execute("ATTACH DATABASE ? AS cloud", (str(source),))
        db.execute("BEGIN IMMEDIATE")
        for table in ("configs", "metrics", "system_metrics"):
            columns = [row[1] for row in db.execute(f"PRAGMA main.table_info({table})") if row[1] != "id"]
            remote = [row[1] for row in db.execute(f"PRAGMA cloud.table_info({table})") if row[1] != "id"]
            if not columns or set(columns) != set(remote):
                raise ValueError(f"Incompatible Trackio schema for {table}. Pull into a fresh --dest.")
            key = "run_id" if "run_id" in columns else "run_name"
            fields = ", ".join('"' + col.replace('"', '""') + '"' for col in columns)
            db.execute(
                f"DELETE FROM main.{table} WHERE {key} IN (SELECT {key} FROM cloud.{table} "
                f"UNION SELECT {key} FROM cloud.configs)"
            )
            db.execute(f"INSERT INTO main.{table} ({fields}) SELECT {fields} FROM cloud.{table}")
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("Invalid merged Trackio database")


def replay(volume, directory, project):
    added = 0
    for entry in volume.listdir("experiments"):
        folder = entry.path.rstrip("/")
        if not any(item.path.endswith("/comparison.json") for item in volume.listdir(folder)):
            continue
        state = json.loads(b"".join(volume.read_file(f"{folder}/state.json")))
        report = json.loads(b"".join(volume.read_file(f"{folder}/comparison.json")))
        if state.get("comparison") != report:
            raise ValueError(f"Inconsistent saved comparison in {folder}")
        added += publish_comparison(directory, project, state)
    return added


def sync(volume, project, dest, backfill=False, preview=False):
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", project):
        raise ValueError("Expected a Trackio project name")
    dest.mkdir(parents=True, exist_ok=True)
    remote = f"trackio/{project}.db"
    target = dest / f"{project}.db"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        snapshot = Path(tmp) / target.name
        original = b"".join(volume.read_file(remote))
        snapshot.write_bytes(original)
        check_database(snapshot)
        if backfill or preview:
            added = replay(volume, snapshot.parent, project)
            sys.stdout.write(f"{project}: {added} new comparison runs\n")
            with closing(sqlite3.connect(snapshot)) as db:
                if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                    raise RuntimeError("Trackio snapshot still has a writer")
            check_database(snapshot)
            if preview:
                return
            if added:
                with project_writer(project):
                    if b"".join(volume.read_file(remote)) != original:
                        raise RuntimeError("Modal changed during replay. Retry with a fresh snapshot.")
                    backup = Path(tmp) / "original.db"
                    backup.write_bytes(original)
                    digest = hashlib.sha256(original).hexdigest()
                    with volume.batch_upload(force=True) as batch:
                        batch.put_file(backup, f"trackio-backups/{project}/{digest}.db")
                    if b"".join(volume.read_file(f"trackio-backups/{project}/{digest}.db")) != original:
                        raise RuntimeError("Trackio backup verification failed")
                    with volume.batch_upload(force=True) as batch:
                        batch.put_file(snapshot, remote)
                    if b"".join(volume.read_file(remote)) != snapshot.read_bytes():
                        raise RuntimeError(f"Modal verification failed. Original backup digest {digest}")
        merge_snapshot(snapshot, target)
    sys.stdout.write(f"Synced {remote} to {target}\n")


def refresh_local(volume, project):
    """Report a failed local refresh without turning a completed GPU job into a retry."""
    dest = Path(os.environ.get("TRACKIO_PULL_DIR") or Path(__file__).resolve().parents[1] / "trackio-halo")
    try:
        sync(volume, project, dest)
    except Exception as exc:  # noqa: BLE001 — the cloud copy is already committed
        sys.stderr.write(f"Trackio sync failed: {exc}. Retry scripts/pull_trackio_modal.sh --project {project}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--dest", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backfill", action="store_true")
    mode.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    sync(modal.Volume.from_name(args.volume), args.project, args.dest, args.backfill, args.preview)
