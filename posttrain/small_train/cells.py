"""Cell config, run ids and result tables — shared by modal_app.py and local_run.py.

Pure Python (no modal / torch imports).
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import data as catalog_data

MODES = ("lora", "qlora", "full")
TRACKIO_RUN_MODES = ("stable", "unique")
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def csv_list(s: str) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def resolve_domain(cfg: dict) -> str | None:
    """Catalog domain for Trackio Group-by: ``cfg['domain']``, else sources' domains."""
    if cfg.get("domains_multiple"):
        return "+".join(cfg["domains_multiple"])
    if cfg.get("domain"):
        return cfg["domain"]
    sources = cfg.get("sources") or []
    if not sources:
        return None
    entries = catalog_data.all_entries()
    return "+".join(sorted({(entries.get(s) or {}).get("domain") or "nodomain" for s in sources}))


_TRACKIO_RECIPE_KEYS = (
    "n_train",
    "n_eval",
    "lr",
    "lora_r",
    "max_length",
    "batch_size",
    "grad_accum",
    "trackio_run",
)


def trackio_run_config(cfg: dict, *, arm: str, student: str | None = None) -> dict:
    """Keys Trackio Group-by reads, plus recipe scalars present on ``cfg``.

    ``arm`` is ``train`` on the Trainer run, ``base`` / ``tuned`` on the score arms.
    """
    out = {
        "domain": resolve_domain(cfg),
        "student": student if student is not None else cfg.get("student"),
        "mode": cfg.get("mode"),
        "arm": arm,
    }
    for key in _TRACKIO_RECIPE_KEYS:
        if key in cfg and cfg[key] is not None:
            out[key] = cfg[key]
    return out


def _run_stem(cfg: dict) -> str:
    """Stable recipe stem: ``<student>_<domain>[_src-…]_<mode>`` (no stamp)."""
    what = cfg.get("domain") or ""
    if cfg.get("sources"):
        if not what:
            what = resolve_domain(cfg) or ""
        what += "_src-" + "+".join(cfg["sources"])[:60]
    elif cfg.get("domains_multiple") and not what:
        what = resolve_domain(cfg) or ""
    student = cfg.get("student") or "default"
    return f"{student}_{what}_{cfg['mode']}"


def run_id(cfg: dict) -> str:
    """Filesystem id: stem plus UTC stamp so artifact dirs never overwrite."""
    stamp = datetime.now(timezone.utc).strftime("%m%d-%H%M%S%f")[:-4]
    return f"{_run_stem(cfg)}_{stamp}"


def trackio_run_name(cfg: dict) -> str:
    """Trackio sidebar name: stable stem, or stamped when ``trackio_run`` is ``unique``."""
    mode = cfg.get("trackio_run") or "stable"
    if mode == "unique":
        return cfg.get("run_id") or run_id(cfg)
    return _run_stem(cfg)


def replace_trackio_runs(project: str, names: list[str]) -> None:
    """Delete prior Trackio runs (train + score arms). Missing names are ignored."""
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


def base_cfg(**kw) -> dict:
    trackio_run = kw.get("trackio_run", "stable") or "stable"
    if trackio_run not in TRACKIO_RUN_MODES:
        raise SystemExit(f"--trackio-run must be one of {', '.join(TRACKIO_RUN_MODES)}")
    cfg = {
        "domain": kw["domain"] or None,
        "sources": csv_list(kw["sources"]) or None,
        "jsonl": kw.get("jsonl") or None,
        "domains_multiple": kw.get("domains_multiple") or [],
        "dataset_dir": kw.get("dataset_dir") or None,
        "student": kw["student"] or None,
        "mode": kw["mode"],
        "n_train": kw["n_train"],
        "n_eval": kw["n_eval"],
        "max_length": kw["max_length"],
        "epochs": kw["epochs"],
        "max_steps": kw["max_steps"],
        "batch_size": kw["batch_size"],
        "grad_accum": kw["grad_accum"],
        "lr": kw["lr"],
        "lora_r": kw["lora_r"],
        "lora_alpha": kw["lora_alpha"],
        "tasks": csv_list(kw["tasks"]),
        "extra_tasks": csv_list(kw["extra_tasks"]),
        "eval_limit": kw["eval_limit"],
        "eval_batch_size": kw["eval_batch_size"],
        "skip_lm_eval": kw["skip_lm_eval"],
        "halo_only": kw["halo_only"],
        "seed": kw["seed"],
        "tag": kw["tag"] or None,
        "save_model": kw["save_model"],
        "eval_points": kw.get("eval_points", 5),
        "logging_steps": kw.get("logging_steps", 0),
        "lr_scheduler": kw.get("lr_scheduler", "cosine"),
        "warmup_ratio": kw.get("warmup_ratio", 0.03),
        "report_to": csv_list(kw.get("report_to", "tensorboard,trackio")),
        "project": "halo-small-train",
        "trackio_run": trackio_run,
        # full FT on a small GPU: bf16 weights + 8-bit AdamW instead of fp32 master + AdamW.
        "full_bf16": bool(kw.get("full_bf16", False)),
        # data loading: auto = local HF cache → saved slice → Hub stream (see data.DataLimits)
        "data_mode": kw.get("data_mode", "auto"),
        "shuffle_buffer": kw.get("shuffle_buffer", 5000),
        "stream_timeout": kw.get("stream_timeout", 120.0),
        "max_shards": kw.get("max_shards", 1),
        "refresh_data": bool(kw.get("refresh_data", False)),
    }
    if not cfg["domain"] and not cfg["sources"] and not cfg["jsonl"]:
        raise SystemExit("pass --domain, --sources, or --jsonl")
    if cfg["jsonl"] and not cfg["domain"]:
        raise SystemExit("--jsonl needs --domain for the frozen eval tasks")
    if cfg["mode"] not in MODES:
        raise SystemExit(f"--mode must be one of {', '.join(MODES)}")
    cfg["run_id"] = run_id(cfg)
    cfg["trackio_name"] = trackio_run_name(cfg)
    return cfg


def short(res: dict) -> str:
    cfg = res.get("config") or {}
    if res.get("status") != "ok":
        return f"{cfg.get('run_id')}: {res.get('status')} — {res.get('error')}"
    el = res.get("eval_loss")
    if el:
        parts = [f"{cfg['run_id']}: eval_loss {el['base']:.3f}→{el['tuned']:.3f} ({el['delta_pct']:+.1f}%)"]
    else:
        parts = [f"{cfg['run_id']}: eval only (no train sources)"]
    for task, row in ((res.get("lm_eval") or {}).get("tasks") or {}).items():
        if row.get("delta") is not None:
            parts.append(f"{task} {row['base']:.3f}→{row['tuned']:.3f} ({row['delta']:+.3f})")
        elif row.get("base") is not None:
            parts.append(f"{task} {row['base']:.3f}")
    return "  |  ".join(parts)


def fmt(v, nd=3) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def _scores(row: dict) -> dict:
    """Every score of one lm-eval row; a result that saved only its headline yields that one."""
    return row.get("metrics") or {row.get("metric"): row}


def eval_arms(result: dict) -> dict[str, dict[str, float]]:
    """``base`` and ``tuned`` evaluation values of one result, under the same metric names.

    ``score/loss/<set>`` is held-out loss; ``score/perplexity/<set>`` is ``exp(loss)``;
    ``score/delta/loss/<set>`` is tuned−base on the tuned arm only;
    ``score/<task>/<metric>`` is each lm-eval score.
    """
    from trackio_metrics import perplexity

    rows: dict[str, dict] = {}
    if result.get("eval_loss"):
        rows["loss/heldout"] = result["eval_loss"]
    for name, row in (result.get("heldout_by_source") or {}).items():
        rows[f"loss/{name}"] = row
    for task, row in ((result.get("lm_eval") or {}).get("tasks") or {}).items():
        for metric, score in _scores(row).items():
            if metric and catalog_data.is_score(metric, score.get("base")):
                rows[f"{task}/{metric.replace(',', '_')}"] = score

    arms = {
        arm: {f"score/{k}": r[arm] for k, r in rows.items() if r.get(arm) is not None}
        for arm in ("base", "tuned")
    }
    for key, row in list(rows.items()):
        if not key.startswith("loss/"):
            continue
        set_name = key[len("loss/"):]
        for arm in ("base", "tuned"):
            ppl = perplexity(row.get(arm))
            if ppl is not None:
                arms[arm][f"score/perplexity/{set_name}"] = ppl
        if row.get("base") is not None and row.get("tuned") is not None:
            arms["tuned"][f"score/delta/loss/{set_name}"] = float(row["tuned"]) - float(row["base"])
        elif row.get("delta") is not None:
            arms["tuned"][f"score/delta/loss/{set_name}"] = float(row["delta"])
    return arms


def table(results: list[dict]) -> tuple[str, list[dict]]:
    """Markdown table + flat CSV rows (one row per run × task)."""
    lines = [
        "| run | tag | domain / sources | student | mode | n | steps | eval loss base→tuned (Δ%) "
        "| held-out Δ% by source | lm-eval (base→tuned, Δ) | train min | peak GB | status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    flat: list[dict] = []
    for r in sorted(results, key=lambda x: (x["config"].get("domain") or "", x["config"]["run_id"])):
        cfg = r["config"]
        what = cfg.get("domain") or ""
        if cfg.get("sources"):
            what += (" " if what else "") + "[" + ",".join(cfg["sources"]) + "]"
        tr = r.get("train") or {}
        el = r.get("eval_loss") or {}
        tasks = ((r.get("lm_eval") or {}).get("tasks")) or {}
        ev = "<br>".join(
            f"{t} {metric}{' *' if metric == row.get('metric') else ''}: "
            f"{fmt(score.get('base'))}→{fmt(score.get('tuned'))} ({fmt(score.get('delta'))})"
            for t, row in tasks.items()
            for metric, score in _scores(row).items()
        ) or "—"
        by_src = "<br>".join(f"{k}: {v['delta_pct']:+.1f}%"
                             for k, v in (r.get("heldout_by_source") or {}).items()) or "—"
        loss = (f"{el['base']:.3f}→{el['tuned']:.3f} ({el['delta_pct']:+.1f}%)" if el else "—")
        status = r.get("status") if r.get("status") == "ok" else f"**{r.get('status')}**: {str(r.get('error'))[:80]}"
        lines.append(
            f"| `{cfg['run_id']}` | {cfg.get('tag') or ''} | {what} | {r.get('student') or cfg.get('student')} "
            f"| {cfg['mode']} | {(r.get('data') or {}).get('train', {}).get('kept', '—')} | {tr.get('steps', '—')} "
            f"| {loss} | {by_src} | {ev} | {fmt((tr.get('train_sec') or 0) / 60, 1) if tr else '—'} "
            f"| {tr.get('peak_mem_gb', '—')} | {status} |"
        )
        base = {
            "run_id": cfg["run_id"], "tag": cfg.get("tag"), "domain": cfg.get("domain"),
            "sources": ";".join(cfg.get("sources") or r.get("sources") or []),
            "student": r.get("student"), "mode": cfg["mode"], "gpu": cfg.get("gpu"),
            "n_train": (r.get("data") or {}).get("train", {}).get("kept"),
            "steps": tr.get("steps"), "train_sec": tr.get("train_sec"),
            "peak_mem_gb": tr.get("peak_mem_gb"), "trainable_pct": tr.get("trainable_pct"),
            "eval_loss_base": el.get("base"), "eval_loss_tuned": el.get("tuned"),
            "eval_loss_delta_pct": el.get("delta_pct"), "status": r.get("status"),
        }
        if not tasks:
            flat.append({**base, "task": None, "metric": None, "base": None, "tuned": None, "delta": None})
        for t, row in tasks.items():
            for metric, score in _scores(row).items():
                flat.append({**base, "task": t, "metric": metric, "base": score.get("base"),
                             "tuned": score.get("tuned"), "delta": score.get("delta")})
    return "\n".join(lines), flat


def write_report(results: list[dict], tag: str) -> None:
    md, flat = table(results)
    print("\n" + md)
    RESULTS_DIR.mkdir(exist_ok=True)
    stem = tag or "all"
    (RESULTS_DIR / f"{stem}.md").write_text(
        f"# small_train results — {stem}\n\nNot a claim. lm-eval runs with --eval-limit; "
        f"treat deltas under ~3 points as noise. * marks a task's headline metric.\n\n{md}\n"
    )
    if flat:
        with (RESULTS_DIR / f"{stem}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0]))
            w.writeheader()
            w.writerows(flat)
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwrote {RESULTS_DIR}/{stem}.{{md,csv,json}}")


def print_log(run_id: str, rows: list[dict]) -> None:
    """Markdown table of a Trainer log_history: one row per step, train + eval merged."""
    eval_keys = sorted({k for r in rows for k in r if k.startswith("eval_") and k.endswith("_loss")})
    head = ["step", "epoch", "learning_rate", "grad_norm", "loss", *eval_keys]
    print(f"# {run_id}\n")
    print("| " + " | ".join(h.removeprefix("eval_").removesuffix("_loss") if h.startswith("eval_") else h
                            for h in head) + " |")
    print("|" + " --- |" * len(head))
    # Trainer logs train and eval at the same step as separate entries; merge per step.
    merged: dict[int, dict] = {}
    for r in rows:
        if "train_runtime" in r:
            continue
        merged.setdefault(r.get("step", 0), {}).update(r)
    for step in sorted(merged):
        r = merged[step]
        out = []
        for h in head:
            v = r.get(h)
            out.append("" if v is None else (f"{v:.3g}" if h == "learning_rate" else
                                               f"{v:.4f}" if isinstance(v, float) else str(v)))
        print("| " + " | ".join(out) + " |")
