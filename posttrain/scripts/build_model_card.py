#!/usr/bin/env python3
"""Build a Hugging Face model card (README.md) for one Halo run.

Reads only local files, so it runs on the laptop (no GPU, no Modal):

  runs/<run_id>/meta.json             written by posttrain/modal/halo_app.py::launch
  runs/<run_id>/eval/*/results.json   written by posttrain/modal/release_app.py::evaluate
  configs/<meta.config>               the Halo YAML the run used
  hub/benchmarks.yaml                 display names / dataset ids / headline metric
  hub/card_template.md.j2             the card body

Fetch the small files first (not the checkpoint):

  modal volume get halo-competition-runs <run_id>/meta.json runs/<run_id>/meta.json
  modal volume get halo-competition-runs <run_id>/eval runs/<run_id>/eval

Then:

  uv run --group hub python scripts/build_model_card.py \
      --run-dir runs/<run_id> --repo-id <user>/<name> --status path-check \
      [--baseline runs/baselines/<model>/eval/<label>/results.json --baseline-name "3B Base"]

The YAML header carries license, base_model, base_model_relation, datasets, tags and a
model-index built from full (non --limit) eval rows, so the Hub shows the scores.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import yaml
from huggingface_hub import EvalResult, ModelCardData
from jinja2 import Environment, FileSystemLoader, StrictUndefined

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from posttrain.launch import adapter_from_config  # noqa: E402
from posttrain.layout import HUB_DIR, POSTTRAIN_DIR, REPO_ROOT, load_track, run_config_path  # noqa: E402

TRAINING_CHART_PATH = "halo/training.png"

HALO_URL = "https://whitecircle.com/halo/competition"

STATUSES = {
    "path-check": (
        "path check",
        "A few training steps to prove the Halo load and train path. "
        "This is not a trained model and not a competition result.",
    ),
    "recipe-smoke": (
        "recipe smoke",
        "A short run of the intended recipe to measure memory and throughput. "
        "Not a competition result.",
    ),
    "candidate": (
        "candidate",
        "A full training run under evaluation. Scores are not yet compared with the "
        "pre-registered baseline at the frozen sample size.",
    ),
    "experiment": (
        "matched experiment",
        "The base model and this checkpoint were scored on the same tasks, seeds and "
        "settings. Not a competition submission.",
    ),
    "submission": (
        "competition submission",
        "Submitted to the White Circle Halo Competition. Official standings use hidden "
        "data and an organiser rerun; the scores here are the team's own.",
    ),
}

HPARAM_KEYS = (
    "use_peft", "lora_r", "lora_alpha", "lora_dropout", "lora_target_modules",
    "learning_rate", "lr_scheduler_type", "warmup_steps", "warmup_ratio",
    "num_train_epochs", "max_steps", "per_device_train_batch_size",
    "gradient_accumulation_steps", "max_length", "packing", "optim", "weight_decay",
    "seed", "bf16", "temperature", "alpha", "kd_loss", "chunked_loss",
    "beta", "loss_type", "desirable_weight", "undesirable_weight",
)


def _git_commit() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=POSTTRAIN_DIR, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=POSTTRAIN_DIR, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _base_license(base_model: str, offline: bool) -> str | None:
    if offline:
        return None
    try:
        from huggingface_hub import model_info

        info = model_info(base_model)
        data = info.card_data.to_dict() if info.card_data else {}
        return data.get("license")
    except Exception as exc:  # network / gated / missing card
        print(f"warn: could not read licence of {base_model}: {exc}", file=sys.stderr)
        return None


def format_bytes(size: int) -> str:
    """Decimal-free binary size, one decimal above bytes."""
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _pack_png(width: int, height: int, rgb: bytes) -> bytes:
    """Encode tightly packed RGB rows (no alpha) as a PNG."""
    raw = b"".join(b"\x00" + rgb[y * width * 3 : (y + 1) * width * 3] for y in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(raw, 9))
        + _png_chunk(b"IEND", b"")
    )


def _blend(canvas: bytearray, width: int, x: int, y: int, color: tuple[int, int, int], alpha: float) -> None:
    if x < 0 or y < 0 or x >= width:
        return
    height = len(canvas) // (width * 3)
    if y >= height:
        return
    i = (y * width + x) * 3
    for c in range(3):
        canvas[i + c] = int(canvas[i + c] * (1 - alpha) + color[c] * alpha)


def _draw_line(
    canvas: bytearray,
    width: int,
    height: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: tuple[int, int, int],
) -> None:
    steps = max(int(abs(x1 - x0)), int(abs(y1 - y0)), 1)
    for i in range(steps + 1):
        t = i / steps
        x = x0 + (x1 - x0) * t
        y = y0 + (y1 - y0) * t
        for dx, dy, alpha in ((0, 0, 1.0), (1, 0, 0.35), (0, 1, 0.35), (-1, 0, 0.35), (0, -1, 0.35)):
            _blend(canvas, width, int(round(x)) + dx, int(round(y)) + dy, color, alpha)


def render_training_chart(series: dict | None) -> bytes | None:
    """PNG of train/eval loss versus step. None when both series are empty."""
    loss = list((series or {}).get("loss") or [])
    eval_loss = list((series or {}).get("eval_loss") or [])
    if not loss and not eval_loss:
        return None
    width, height = 720, 360
    left, right, top, bottom = 48, 24, 24, 40
    canvas = bytearray([248, 249, 250] * (width * height))
    # Plot frame
    for x in range(left, width - right):
        _blend(canvas, width, x, top, (220, 223, 228), 1.0)
        _blend(canvas, width, x, height - bottom, (220, 223, 228), 1.0)
    for y in range(top, height - bottom):
        _blend(canvas, width, left, y, (220, 223, 228), 1.0)
        _blend(canvas, width, width - right - 1, y, (220, 223, 228), 1.0)

    values = [p["value"] for p in loss + eval_loss if isinstance(p.get("value"), (int, float))]
    steps = [p["step"] for p in loss + eval_loss if isinstance(p.get("step"), (int, float))]
    if not values or not steps:
        return None
    ymin, ymax = min(values), max(values)
    if math.isclose(ymin, ymax):
        ymin -= 0.5
        ymax += 0.5
    xmin, xmax = min(steps), max(steps)
    if math.isclose(xmin, xmax):
        xmax = xmin + 1.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    def map_point(step: float, value: float) -> tuple[float, float]:
        x = left + (step - xmin) / (xmax - xmin) * (plot_w - 1)
        y = top + (1.0 - (value - ymin) / (ymax - ymin)) * (plot_h - 1)
        return x, y

    for points, color in ((loss, (37, 99, 235)), (eval_loss, (220, 38, 38))):
        mapped = [map_point(p["step"], p["value"]) for p in points]
        for (x0, y0), (x1, y1) in zip(mapped, mapped[1:]):
            _draw_line(canvas, width, height, x0, y0, x1, y1, color)
        for x, y in mapped:
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    if dx * dx + dy * dy <= 4:
                        _blend(canvas, width, int(round(x)) + dx, int(round(y)) + dy, color, 1.0)
    # Legend swatches (loss blue, eval_loss red); labels live in the card markdown.
    for label_color, x0 in (((37, 99, 235), 56), ((220, 38, 38), 140)):
        for x in range(x0, x0 + 18):
            for y in range(12, 20):
                _blend(canvas, width, x, y, label_color, 1.0)
    return _pack_png(width, height, bytes(canvas))


def summarize_trackio(series: dict | None) -> dict | None:
    """Template fields for the training-curves section, or None when nothing to show."""
    if not series:
        return None
    loss = series.get("loss") or []
    eval_loss = series.get("eval_loss") or []
    if not loss and not eval_loss:
        return None
    tps = series.get("last_step_tokens_per_second")
    peak = series.get("peak_allocated_gb")
    return {
        "chart_path": TRAINING_CHART_PATH,
        "has_loss": bool(loss),
        "has_eval_loss": bool(eval_loss),
        "tokens_per_second": f"{tps:,.0f}" if isinstance(tps, (int, float)) else None,
        "peak_memory_gb": f"{peak:.1f}" if isinstance(peak, (int, float)) else None,
    }


def default_card_title(meta: dict, repo_id: str, *, adapter: str | None = None) -> str:
    student = str(meta.get("student_id") or "").strip()
    domain = str(meta.get("domain") or "").strip()
    method = str(meta.get("method") or "").strip()
    adapter_name = (adapter or str(meta.get("adapter") or "").strip()).strip()
    if student and domain and method and adapter_name:
        return f"{student} · {domain} · {method} · {adapter_name}"
    if student and domain:
        return f"{student} · {domain}"
    return repo_id.split("/")[-1]


def describe_dataset(raw: str) -> dict:
    """One training source: a Hub id, or a checkout file with its row count and bytes."""
    text = str(raw)
    dataset_id, _, split = text.partition("@")
    local = Path(dataset_id)
    if not local.is_file():
        local = REPO_ROOT / dataset_id
    if local.is_file():
        payload = local.read_bytes()
        rows = payload.count(b"\n") + (1 if payload and not payload.endswith(b"\n") else 0)
        return {
            "kind": "local",
            "id": dataset_id,
            "split": split or None,
            "rows": rows,
            "bytes": len(payload),
            "size": format_bytes(len(payload)),
        }
    return {
        "kind": "hub",
        "id": dataset_id,
        "split": split or None,
        "rows": None,
        "bytes": None,
        "size": "—",
    }


def _load_evals(paths: list[Path]) -> dict[str, dict]:
    """task -> best row: newest full run, else newest limited run."""
    best: dict[str, dict] = {}
    for p in paths:
        doc = json.loads(p.read_text())
        if doc.get("schema") != "halo-eval/v1":
            print(f"skip {p}: not halo-eval/v1", file=sys.stderr)
            continue
        for task, row in (doc.get("tasks") or {}).items():
            cand = {**row, "_doc": doc, "_limited": bool(doc.get("limit"))}
            rank = (not cand["_limited"], doc.get("started_at", ""))
            cur = best.get(task)
            if cur is None or rank > (not cur["_limited"], cur["_doc"].get("started_at", "")):
                best[task] = cand
    return best


def _pick_metric(task: str, row: dict, bench: dict) -> tuple[str, dict, bool]:
    metrics = row.get("metrics") or {}
    want = bench.get("metric")
    if want and want in metrics:
        return want, metrics[want], False
    for key, val in metrics.items():
        if isinstance(val.get("value"), (int, float)):
            return key, val, True
    raise ValueError(f"{task}: no numeric metric in results")


def _validate_comparison_doc(doc: dict, *, run_id: str | None = None) -> None:
    """Reject a malformed halo-comparison/v1 document. ``run_id`` binds the outer card comparison."""
    if doc.get("schema") != "halo-comparison/v1":
        raise ValueError("comparison must be halo-comparison/v1")
    if run_id is not None and doc.get("run_id") != run_id:
        raise ValueError("comparison must be halo-comparison/v1 for this run_id")
    seeds = doc.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("comparison requires integer seeds")
    if len(set(seeds)) != len(seeds) or doc.get("repeats") != len(seeds):
        raise ValueError("comparison repeats must match its unique seeds")
    settings = doc.get("settings") or {}
    tasks = doc.get("tasks")
    if not settings.get("tasks_requested") or not isinstance(tasks, dict) or not tasks:
        raise ValueError("comparison requires requested tasks and task results")
    missing = set(settings["tasks_requested"]) - set(tasks)
    if missing:
        raise ValueError(f"comparison missing requested tasks: {sorted(missing)}")
    if type(doc.get("limited")) is not bool or doc["limited"] != bool(settings.get("limit")):
        raise ValueError("comparison limit metadata is inconsistent")


def _load_comparison(path: Path, run_id: str) -> tuple[dict, dict, dict]:
    """Adapt matched means to card rows, rejecting another run or incomplete repeats."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    _validate_comparison_doc(doc, run_id=run_id)
    seeds = doc["seeds"]
    settings = doc.get("settings") or {}
    runs, baselines = {}, {}
    for task, row in doc["tasks"].items():
        if not row.get("metrics"):
            raise ValueError(f"comparison missing metrics for {task}")
        trained_metrics, baseline_metrics = {}, {}
        for metric, scores in row["metrics"].items():
            per_seed = scores.get("per_seed") or []
            if len(per_seed) != len(seeds) or sorted(item["seed"] for item in per_seed) != sorted(seeds):
                raise ValueError(f"comparison {task}/{metric} has missing or duplicate seeds")
            for key in ("baseline", "trained", "delta"):
                values = [item.get(key) for item in per_seed]
                value = scores.get(f"{key}_mean")
                if any(type(item) not in (int, float) or not math.isfinite(item) for item in [*values, value]):
                    raise ValueError(f"comparison {task}/{metric} requires finite scores")
                if not math.isclose(value, math.fsum(values) / len(values), rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"comparison {task}/{metric} mean differs from its repeats")
            if any(not math.isclose(item["delta"], item["trained"] - item["baseline"],
                                    rel_tol=1e-12, abs_tol=1e-12) for item in per_seed):
                raise ValueError(f"comparison {task}/{metric} has inconsistent deltas")
            trained_metrics[metric] = {"value": scores["trained_mean"]}
            baseline_metrics[metric] = {"value": scores["baseline_mean"]}
        runs[task] = {
            **row, "metrics": trained_metrics, "_limited": doc["limited"],
            "_doc": {**settings, "seed": ", ".join(map(str, seeds))},
        }
        baselines[task] = {"metrics": baseline_metrics}
    return runs, baselines, doc


def _adapter_label(adapter: str) -> str:
    return {"lora": "LoRA", "qlora": "QLoRA", "full": "full fine-tune"}.get(adapter, adapter)


def _method_label(method: str, adapter: str) -> str:
    names = {
        "sft": "Supervised fine-tuning",
        "teacher-distill": "Teacher distillation",
        "dpo": "Direct preference optimization",
        "preference/dpo": "Direct preference optimization",
        "kto": "Kahneman–Tversky optimization",
        "grpo/offline": "Offline GRPO",
        "offline": "Offline GRPO",
    }
    return f"{names.get(method, method)} ({_adapter_label(adapter)})"


def _hparams_from_config(cfg: dict, *, max_steps: object | None = None) -> list[tuple[str, object]]:
    hparams = [
        (k, ", ".join(map(str, cfg[k])) if isinstance(cfg[k], list) else cfg[k])
        for k in HPARAM_KEYS
        if k in cfg
    ]
    if max_steps and "max_steps" not in cfg:
        hparams.append(("max_steps (CLI)", max_steps))
    return hparams


def _datasets_from_config(cfg: dict) -> list[dict]:
    datasets_raw = cfg.get("dataset") or []
    if isinstance(datasets_raw, str):
        datasets_raw = [datasets_raw]
    return [describe_dataset(d) for d in datasets_raw]


def _load_pipeline_stages(run_dir: Path, meta: dict) -> list[dict]:
    """One section per ``training-config-stage-<n>.yaml`` when a stack left more than one."""
    paths = sorted(
        run_dir.glob("training-config-stage-*.yaml"),
        key=lambda path: path.name,
    )
    if len(paths) < 2:
        return []
    stage_meta = meta.get("stages") if isinstance(meta.get("stages"), list) else []
    sections = []
    for index, path in enumerate(paths):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(cfg, dict):
            raise ValueError(f"{path.name} must be a mapping")
        record = stage_meta[index] if index < len(stage_meta) and isinstance(stage_meta[index], dict) else {}
        method = str(record.get("method") or meta.get("method") or "sft")
        adapter = str(
            record.get("adapter")
            or adapter_from_config(record.get("config") if isinstance(record.get("config"), dict) else cfg)
        )
        sections.append({
            "index": index + 1,
            "method": method,
            "adapter": adapter,
            "method_label": _method_label(method, adapter),
            "datasets": _datasets_from_config(cfg),
            "hparams": _hparams_from_config(cfg),
        })
    return sections


def _comparison_eval_rows(
    doc: dict,
    by_task: dict[str, tuple[str, dict]],
    *,
    before_name: str,
    after_name: str,
) -> list[dict]:
    """Table rows for one comparison block (base→final or a stored intermediate)."""
    _validate_comparison_doc(doc)
    rows = []
    for task in sorted(doc["tasks"]):
        row = doc["tasks"][task]
        if row.get("parent"):
            continue
        _bid, spec = by_task.get(task, (task, {}))
        metrics = row.get("metrics") or {}
        want = spec.get("metric")
        scored = []
        if want and want in metrics:
            scored.append((want, metrics[want], False))
        for name, scores in metrics.items():
            if name == want:
                continue
            if isinstance(scores.get("trained_mean"), (int, float)):
                scored.append((name, scores, False))
            elif isinstance((scores or {}).get("value"), (int, float)):
                scored.append((name, scores, True))
        for metric, scores, auto in scored:
            trained = scores.get("trained_mean")
            baseline = scores.get("baseline_mean")
            if trained is None and isinstance(scores.get("value"), (int, float)):
                continue
            delta = "—"
            if isinstance(trained, (int, float)) and isinstance(baseline, (int, float)):
                delta = f"{trained - baseline:+.4f}"
            rows.append({
                "display": spec.get("display", task),
                "split": spec.get("split", "—"),
                "n": row.get("n") if row.get("n") is not None else "—",
                "shots": row.get("num_fewshot") if row.get("num_fewshot") is not None else "—",
                "metric": metric,
                "auto": auto,
                "value": _fmt({"value": trained}) + (" (limit)" if doc["limited"] else ""),
                "baseline": _fmt({"value": baseline}),
                "delta": delta,
                "before_name": before_name,
                "after_name": after_name,
            })
    return rows


def _stage_comparison_blocks(comparison: dict | None, by_task: dict) -> list[dict]:
    """Render stored base→intermediate and intermediate→final blocks when present."""
    if not comparison:
        return []
    blocks = []
    for key, title, before_name, after_name in (
        ("base_to_intermediate", "Base → after stage 1", "Base", "After stage 1"),
        ("intermediate_to_final", "After stage 1 → final", "After stage 1", "Final"),
    ):
        nested = comparison.get(key)
        if not isinstance(nested, dict) or nested.get("schema") != "halo-comparison/v1":
            continue
        rows = _comparison_eval_rows(
            nested, by_task, before_name=before_name, after_name=after_name,
        )
        if rows:
            blocks.append({"title": title, "rows": rows, "before_name": before_name, "after_name": after_name})
    return blocks


def _fmt(v: dict | None) -> str:
    if not v or not isinstance(v.get("value"), (int, float)):
        return "—"
    s = f"{v['value']:.4f}"
    if isinstance(v.get("stderr"), (int, float)):
        s += f" ± {v['stderr']:.4f}"
    return s


def _task_to_bench(benchmarks: dict) -> dict[str, tuple[str, dict]]:
    out = {}
    for bid, spec in benchmarks.items():
        # A harness row (task: null) reports its results under its benchmark id.
        task = spec.get("task", bid) or (bid if spec.get("harness") else None)
        if task:
            out[task] = (bid, spec)
    return out


def build(args: argparse.Namespace) -> str:
    run_dir = Path(args.run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    track = load_track(meta.get("track"))
    cfg_path = run_dir / "training-config.yaml"
    if not cfg_path.is_file():
        cfg_path = run_config_path(meta)
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.is_file() else {}
    if not cfg:
        print(f"warn: config {cfg_path} not found; hyperparameters omitted", file=sys.stderr)

    base_model = meta.get("base_model") or cfg.get("model_name_or_path") or meta.get("model_name_or_path")
    if not base_model:
        raise SystemExit("cannot tell the base model: no model_name_or_path in config or meta")
    teacher_model = cfg.get("teacher_model")
    method = meta.get("method", "sft")
    adapter = str(meta.get("adapter") or "").strip() or adapter_from_config(cfg)
    artifact_kind = meta.get("artifact_kind")
    is_adapter = artifact_kind is None and adapter in {"lora", "qlora"}
    datasets = _datasets_from_config(cfg)
    pipeline_stages = _load_pipeline_stages(run_dir, meta)

    benchmarks = yaml.safe_load((HUB_DIR / "benchmarks.yaml").read_text()).get("benchmarks", {})
    by_task = _task_to_bench(benchmarks)

    comparison = None
    if getattr(args, "comparison", ""):
        if args.baseline:
            raise ValueError("--comparison already contains baselines; omit --baseline")
        runs, base_rows, comparison = _load_comparison(
            Path(args.comparison), meta.get("run_id", run_dir.name)
        )
    else:
        runs = _load_evals(sorted(run_dir.glob("eval/*/results.json")))
        base_rows = _load_evals([Path(p) for p in args.baseline]) if args.baseline else {}

    rows, eval_results, limited = [], [], False
    first_doc = None
    for task in sorted(runs):
        row = runs[task]
        if row.get("parent"):  # subtask of a group (bbh, mmlu_pro…): the group row speaks
            continue
        first_doc = first_doc or row["_doc"]
        _bid, spec = by_task.get(task, (task, {}))
        metric, val, auto = _pick_metric(task, row, spec)
        scored = [(metric, val, auto)]
        for name, extra in (row.get("metrics") or {}).items():
            if name != metric and isinstance((extra or {}).get("value"), (int, float)):
                scored.append((name, extra, False))
        brow = base_rows.get(task)
        limited |= row["_limited"]
        for metric, val, auto in scored:
            bval = (brow or {}).get("metrics", {}).get(metric)
            delta = "—"
            if bval and isinstance(bval.get("value"), (int, float)):
                delta = f"{val['value'] - bval['value']:+.4f}"
            rows.append({
                "display": spec.get("display", task),
                "split": spec.get("split", "—"),
                "n": row.get("n") if row.get("n") is not None else "—",
                "shots": row.get("num_fewshot") if row.get("num_fewshot") is not None else "—",
                "metric": metric,
                "auto": auto,
                "value": _fmt(val) + (" (limit)" if row["_limited"] else ""),
                "baseline": _fmt(bval),
                "delta": delta,
            })
            # Hazard monitors (wmdp_cyber) stay in the table but never in model-index.
            if not row["_limited"] and not spec.get("monitor") and isinstance(
                val.get("value"), (int, float)
            ):
                metric_name, _, filt = metric.partition(",")
                eval_results.append(EvalResult(
                    task_type=spec.get("task_type", "text-generation"),
                    dataset_type=spec.get("hf_dataset") or task,
                    dataset_name=spec.get("display", task),
                    dataset_config=spec.get("config"),
                    dataset_split=spec.get("split"),
                    metric_type=metric_name,
                    metric_name=(
                        f"{metric_name} ({filt}, {row.get('num_fewshot')}-shot)"
                        if filt and filt != "none" else metric_name
                    ) + (f" (mean over {comparison['repeats']} seeds)" if comparison else ""),
                    metric_value=round(float(val["value"]), 4),
                    source_name=f"Self-reported ({spec.get('harness') or 'lm-eval'})",
                    source_url=f"https://huggingface.co/{args.repo_id}/tree/main/eval",
                ))

    license_ = args.license or _base_license(base_model, args.offline) or "other"
    tags = ["halo", "halo-competition", track.track_id, track.name, method, adapter]
    if teacher_model:
        tags.append("distillation")
    if meta.get("domain"):
        tags.append(meta["domain"])
    tags += args.tag

    model_name = args.repo_id.split("/")[-1]
    title = args.title or default_card_title(meta, args.repo_id, adapter=adapter)
    trackio = summarize_trackio(getattr(args, "trackio_series", None))
    card_data = ModelCardData(
        model_name=model_name,
        license=license_,
        language=args.language,
        base_model=base_model,
        base_model_relation="adapter" if is_adapter else "finetune",
        library_name="peft" if is_adapter else "transformers",
        pipeline_tag="text-generation",
        datasets=[d["id"] for d in datasets if d["kind"] == "hub"] or None,
        tags=tags,
        eval_results=eval_results or None,
    )

    if is_adapter:
        usage = (
            "from peft import AutoPeftModelForCausalLM\n"
            "from transformers import AutoTokenizer\n\n"
            f'repo = "{args.repo_id}"\n'
            'model = AutoPeftModelForCausalLM.from_pretrained(repo, dtype="bfloat16", device_map="auto")\n'
            f'tok = AutoTokenizer.from_pretrained(repo)  # falls back to "{base_model}" if absent'
        )
    else:
        usage = (
            "from transformers import pipeline\n\n"
            f'pipe = pipeline("text-generation", model="{args.repo_id}", dtype="bfloat16", device_map="auto")\n'
            'print(pipe([{"role": "user", "content": "Hello"}], max_new_tokens=128))'
        )

    compose = (
        f"python scripts/compose_config.py compose --method {method} "
        f"--domain {meta.get('domain')} --student {meta.get('student_id')}"
        f" --adapter {adapter}"
        + (f" --teacher {meta['teacher_id']}" if meta.get("teacher_id") else "")
    )
    steps = meta.get("max_steps") or cfg.get("max_steps")
    launch = (
        f"POSTTRAIN_TRACK={track.name} modal run modal/halo_app.py::launch "
        f"--method {method} --config {meta['config']}"
        + (f" --max-steps {steps}" if steps else " --max-steps 0")
        + (f" --overrides={shlex.quote(meta['overrides'])}" if meta.get("overrides") else "")
        + (f" --variant {meta['variant']}" if meta.get("variant") else "")
    )
    repro = "\n".join([
        compose,
        launch,
        "modal run modal/release_app.py::evaluate --run-id <run_id>",
    ])

    hparams = _hparams_from_config(cfg, max_steps=meta.get("max_steps"))

    elapsed = meta.get("elapsed_sec")
    heldout = None
    raw_heldout = (comparison or {}).get("heldout_loss") or meta.get("heldout_loss")
    if isinstance(raw_heldout, dict) and all(
        isinstance(raw_heldout.get(key), (int, float)) for key in ("base", "trained", "delta")
    ):
        heldout = {
            "last_step": raw_heldout.get("last_step"),
            "global_step": raw_heldout.get("global_step"),
            "base": f"{raw_heldout['base']:.4f}",
            "trained": f"{raw_heldout['trained']:.4f}",
            "delta": f"{raw_heldout['delta']:+.4f}",
        }
    weights_bytes = getattr(args, "weights_bytes", None)
    status_label, status_note = STATUSES[args.status]
    method_label = _method_label(method, adapter)
    stages = meta.get("stages")
    if isinstance(stages, list) and len(stages) > 1:
        stage_bits = []
        for stage in stages:
            stage_method = stage.get("method", "?")
            stage_adapter = stage.get("adapter") or adapter_from_config(stage.get("config") or {})
            stage_bits.append(
                f"{stage_method} ({_adapter_label(stage_adapter)})"
            )
        method_label = " → ".join(stage_bits)
    stage_comparisons = _stage_comparison_blocks(comparison, by_task)

    env = Environment(
        loader=FileSystemLoader(str(HUB_DIR)), undefined=StrictUndefined,
        trim_blocks=False, keep_trailing_newline=True,
    )
    body = env.get_template("card_template.md.j2").render(
        card_data=card_data.to_yaml(),
        title=title,
        summary=args.summary or (
            f"{method_label} of {base_model} on the `{meta.get('domain')}` domain mix, "
            "trained with Halo for the White Circle Halo Competition."
        ),
        status_label=status_label.capitalize(),
        status_note=status_note,
        base_model=base_model,
        base_revision=meta.get("base_revision") or cfg.get("model_revision"),
        teacher_model=teacher_model,
        method_label=method_label,
        weights_label=(
            "Merged BF16 weights"
            if artifact_kind == "merged"
            else "QLoRA adapter (load on top of the 4-bit base)"
            if is_adapter and adapter == "qlora"
            else "LoRA adapter (load on top of the base model)"
            if is_adapter
            else "Full weights"
        ),
        weights_size=format_bytes(weights_bytes) if isinstance(weights_bytes, int) and weights_bytes > 0 else "",
        domain=meta.get("domain") or "—",
        student_id=meta.get("student_id") or "—",
        halo_url=HALO_URL,
        halo_image=meta.get("halo_image", "—"),
        run_id=meta.get("run_id", run_dir.name),
        arm=meta.get("arm") or "—",
        track_id=track.track_id,
        usage_snippet=usage,
        datasets=datasets,
        hparams=hparams,
        pipeline_stages=pipeline_stages,
        stage_comparisons=stage_comparisons,
        hardware=f"{meta.get('nproc', 1)}× NVIDIA H100 80GB (Modal)",
        wall_clock=f"{elapsed / 3600:.2f} h" if isinstance(elapsed, (int, float)) else "—",
        max_steps=meta.get("max_steps") or cfg.get("max_steps") or "— (full epochs)",
        heldout=heldout,
        exit_code=meta.get("exit_code", "—"),
        eval_rows=rows,
        lm_eval_version=(first_doc or {}).get("lm_eval_version") or "?",
        eval_seed=(first_doc or {}).get("seed", "—"),
        chat_template_applied=(first_doc or {}).get("apply_chat_template", False),
        has_baseline=bool(base_rows),
        baseline_name=args.baseline_name or "Baseline",
        limited=limited,
        comparison_repeats=comparison["repeats"] if comparison else None,
        trackio=trackio,
        extra_limitations=args.limitation,
        repro=repro,
        has_experiment_provenance=artifact_kind is not None,
        git_commit=_git_commit(),
    )
    if args.status == "submission" and (limited or not eval_results):
        print("warn: status=submission but no full (non --limit) eval rows", file=sys.stderr)
    return body


def write_card_artifacts(args: argparse.Namespace, *, out: Path | None = None) -> tuple[Path, Path | None]:
    """Write README.md and optional ``halo/training.png``; return those paths."""
    card = build(args)
    dest = out or (Path(args.out) if args.out else Path(args.run_dir) / "README.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(card, encoding="utf-8")
    chart = render_training_chart(getattr(args, "trackio_series", None))
    chart_path = None
    if chart is not None:
        chart_path = dest.parent / TRAINING_CHART_PATH
        chart_path.parent.mkdir(parents=True, exist_ok=True)
        chart_path.write_bytes(chart)
    return dest, chart_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="local copy of /runs/<run_id>")
    ap.add_argument("--repo-id", required=True, help="<user-or-org>/<model-name>")
    ap.add_argument("--status", required=True, choices=sorted(STATUSES))
    ap.add_argument("--baseline", action="append", default=[], help="baseline results.json (repeatable)")
    ap.add_argument("--comparison", default="", help="matched halo-comparison/v1 JSON for this run")
    ap.add_argument("--baseline-name", default="")
    ap.add_argument("--license", default="", help="default: base model's licence from the Hub")
    ap.add_argument("--language", nargs="+", default=["en"])
    ap.add_argument("--tag", action="append", default=[])
    ap.add_argument("--limitation", action="append", default=[], help="extra limitation bullet")
    ap.add_argument("--title", default="")
    ap.add_argument("--summary", default="")
    ap.add_argument("--weights-bytes", type=int, default=0, help="uploaded weight bytes, for the card")
    ap.add_argument("--trackio-series", default="", help="JSON file from read_trackio_series (optional)")
    ap.add_argument("--offline", action="store_true", help="skip Hub licence lookup")
    ap.add_argument("--out", default="", help="default: <run-dir>/README.md")
    args = ap.parse_args()
    if args.trackio_series:
        args.trackio_series = json.loads(Path(args.trackio_series).read_text(encoding="utf-8"))
    else:
        args.trackio_series = None

    out, chart = write_card_artifacts(args)
    print(f"wrote {out}")
    if chart is not None:
        print(f"wrote {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
