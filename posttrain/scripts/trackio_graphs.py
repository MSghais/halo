"""Render a self-contained, read-only snapshot for Trackio's custom frontend."""

import argparse
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path


CURVES = {
    "loss": "Loss",
    "mean_token_accuracy": "Token accuracy",
    "learning_rate": "Learning rate",
    "grad_norm": "Gradient norm",
    "step_tokens_per_second": "Tokens per second",
    "step_time_seconds": "Seconds per step",
}


def snapshot(path):
    runs = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        for name, raw in db.execute("SELECT run_name, config FROM configs"):
            config = json.loads(raw) if raw else {}
            runs[name] = {
                key: config.get(key)
                for key in ("training_run", "student", "domain", "stage", "status", "reference", "mode", "seeds")
            }
        for name, timestamp, raw in db.execute("SELECT run_name, timestamp, metrics FROM metrics ORDER BY id"):
            run = runs.setdefault(name, {})
            run["time"] = timestamp
            row = json.loads(raw)
            if "benchmark/summary" in row:
                run["scores"] = row["benchmark/summary"]["_value"]
                run["reported"] = row.get("heldout/tuned_loss")
                run["baseline"] = row.get("heldout/base_loss")
            step = row.get("train/global_step")
            if not isinstance(step, (float, int)) or not math.isfinite(step):
                continue
            for key, title in CURVES.items():
                for arm in ("train", "eval"):
                    value = row.get(f"{arm}/{key}")
                    if isinstance(value, (float, int)) and math.isfinite(value):
                        curves = run.setdefault("curves", {}).setdefault(title, {})
                        curves.setdefault(arm, []).append([step, value])

    training = {r["training_run"]: r for r in runs.values() if r.get("training_run") and "curves" in r}
    views = []
    for name, run in runs.items():
        if "scores" in run:
            source = training.get(run.get("training_run"))
            if source:
                source["paired"] = True
                run["curves"] = source["curves"]
            views.append(dict(run, name=name))
    views.extend(dict(r, name=n) for n, r in runs.items() if "curves" in r and not r.get("paired") and "scores" not in r)
    if not views:
        raise ValueError("No Halo training steps or benchmark summaries found. Use the standard --show view.")
    return sorted(views, key=lambda r: r["time"], reverse=True)


def render(path):
    data = json.dumps(snapshot(path), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    dest = path.parent / f"{path.stem}-graphs" / "index.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(template.replace("/*RUNS*/", data))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    print(render(parser.parse_args().database).resolve().as_uri())
