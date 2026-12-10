#!/usr/bin/env python3
"""Run small_train cells on THIS machine's GPU — same code path as Modal, no Modal.

Same train_core.run() as modal_app.py: HF Trainer, LoRA / QLoRA / full, held-out loss per
source, lm-eval base → tuned. Results land in small_train/runs/<run_id>/ (gitignored)
instead of the Modal volume; base-model lm-eval scores are cached there too.
Trackio (on by default) writes small_train/runs/trackio, project halo-small-train.

Setup once (from halo-competition/):

    uv sync --group local --group local-gpu --group small-train

Examples (sized for a 4 GB laptop GPU — see README "Local GPU"):

    uv run --group local --group local-gpu --group small-train python small_train/local_run.py \\
        train --domain math --mode qlora --student smollm2-360m --n-train 400 --eval-limit 20
    ... local_run.py sweep --domains math --modes lora,qlora --per-source --tag local-a
    ... local_run.py logs <run id substring>
    ... local_run.py report --tag local-a
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import cells  # noqa: E402
import data as catalog_data  # noqa: E402
import domain_mix  # noqa: E402

from posttrain.limits import parse_row_limit  # noqa: E402

RUNS_DIR = HERE / "runs"
# Same tree as the run outputs (gitignored). Project name matches train_core.
LOCAL_TRACKIO_DIR = RUNS_DIR / "trackio"
LOCAL_TRACKIO_PROJECT = "halo-small-train"


def _add_train_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--student", default="smollm2-360m", help="students.yaml key")
    p.add_argument("--n-train", "--train-limit", dest="n_train", type=parse_row_limit, default=1000,
                   help="training rows; full or 0 uses all rows after reserving held-out data")
    p.add_argument("--n-eval", "--heldout-limit", dest="n_eval", type=parse_row_limit, default=100,
                   help="held-out rows; full or 0 uses all remaining rows (both full: 20%% held out)")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.0, help="0 = per-mode default")
    p.add_argument("--lr-scheduler", default="cosine")
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--extra-tasks", default="", help="lm-eval forgetting guard, e.g. arc_easy")
    p.add_argument("--eval-limit", type=parse_row_limit, default=50,
                   help="examples per lm-eval task; full or 0 evaluates the complete task")
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--skip-lm-eval", action="store_true")
    p.add_argument("--halo-only", action="store_true")
    p.add_argument("--eval-points", type=int, default=5)
    p.add_argument("--logging-steps", type=int, default=0)
    p.add_argument(
        "--report-to",
        default="tensorboard,trackio",
        help="tensorboard,trackio or none. trackio writes small_train/runs/trackio",
    )
    p.add_argument(
        "--trackio-run",
        default="stable",
        choices=cells.TRACKIO_RUN_MODES,
        help="stable (default): overwrite the same Trackio name; unique: stamp a new run",
    )
    p.add_argument("--full-fp32", action="store_true",
                   help="full FT with fp32 master weights + AdamW (needs ~16 B/param; default "
                        "locally is bf16 weights + 8-bit AdamW)")
    p.add_argument("--no-progress", action="store_true", help="no tqdm bars (log lines only)")
    p.add_argument("--data-mode", default="auto", choices=catalog_data.DATA_MODES,
                   help="auto: local HF cache → saved slice → Hub stream; stream: skip local; "
                        "download: fetch --max-shards files per source into the HF cache first")
    p.add_argument("--shuffle-buffer", type=int, default=5000,
                   help="Hub stream buffer cap (actual = min(this, 4 × rows)); 0 = first rows only")
    p.add_argument("--stream-timeout", type=float, default=120.0,
                   help="seconds per source when streaming from the Hub (0 = no limit)")
    p.add_argument("--max-shards", type=int, default=1, help="download mode: files per source")
    p.add_argument("--refresh-data", action="store_true", help="ignore saved slices")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument(
        "--jsonl",
        default="",
        help="messages JSONL (e.g. synth physics train); needs --domain for eval tasks",
    )


def _cfg(args: argparse.Namespace, *, domain: str | None, sources: list[str] | None,
         mode: str, tasks: str = "", save_model: bool = False) -> dict:
    domains = list(dict.fromkeys(cells.csv_list(getattr(args, "domains_multiple", ""))))
    dataset_dir = getattr(args, "dataset_dir", "")
    if dataset_dir and getattr(args, "dataset_output", None):
        raise SystemExit("--dataset-dir cannot be combined with --dataset-output")
    if (domains or dataset_dir) and (domain or sources or args.jsonl):
        raise SystemExit("--domains-multiple / --dataset-dir cannot be combined with --domain, --sources or --jsonl")
    if dataset_dir:
        _, _, meta = domain_mix.load(dataset_dir)
        if domains and domains != meta["domains"]:
            raise SystemExit("--domains-multiple differs from the saved dataset selection")
        domains = meta["domains"]
        sources = [source["entry_id"] for source in meta["sources"]]
        catalog_data.log(f"[data] reusing the saved split from seed {meta['seed']}; row limits do not re-split it")
    elif domains:
        sources = [source.entry_id for source in domain_mix.resolve_sources(domains, halo_only=args.halo_only)]
    cfg = cells.base_cfg(
        domain=domain or "", sources=",".join(sources or []), student=args.student, mode=mode,
        n_train=args.n_train, n_eval=args.n_eval, max_length=args.max_length, epochs=args.epochs,
        max_steps=args.max_steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
        lr=args.lr, lora_r=args.lora_r, lora_alpha=args.lora_alpha, tasks=tasks,
        extra_tasks=args.extra_tasks, eval_limit=args.eval_limit,
        eval_batch_size=args.eval_batch_size, skip_lm_eval=args.skip_lm_eval,
        halo_only=args.halo_only, seed=args.seed, tag=args.tag, save_model=save_model,
        eval_points=args.eval_points, logging_steps=args.logging_steps,
        lr_scheduler=args.lr_scheduler, warmup_ratio=args.warmup_ratio, report_to=args.report_to,
        trackio_run=args.trackio_run,
        full_bf16=not args.full_fp32, data_mode=args.data_mode,
        shuffle_buffer=args.shuffle_buffer, stream_timeout=args.stream_timeout,
        max_shards=args.max_shards, refresh_data=args.refresh_data,
        jsonl=getattr(args, "jsonl", "") or None,
        domains_multiple=domains, dataset_dir=dataset_dir,
    )
    cfg["gpu"] = "local"
    cfg["progress"] = not args.no_progress  # tqdm bars; Modal keeps them off (non-TTY logs)
    return cfg


def _gpu_check() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU visible to torch; use modal_app.py or data.py preview (CPU)")
    free, total = torch.cuda.mem_get_info()
    name = torch.cuda.get_device_name(0)
    print(f"[local] {name}: {free / 2**30:.1f} / {total / 2**30:.1f} GiB free", flush=True)


def _enable_local_trackio(cfgs: list[dict]) -> None:
    """Point Trackio at this repo before it is imported. No Space, no Modal volume."""
    if not any("trackio" in (cfg.get("report_to") or []) for cfg in cfgs):
        return
    LOCAL_TRACKIO_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TRACKIO_DIR"] = str(LOCAL_TRACKIO_DIR)
    os.environ.pop("TRACKIO_SPACE_ID", None)
    os.environ.pop("TRACKIO_SERVER_URL", None)
    print(
        f"[local] trackio db: {LOCAL_TRACKIO_DIR}  project={LOCAL_TRACKIO_PROJECT}",
        flush=True,
    )


def _run_cells(cfgs: list[dict], runs_dir: Path) -> list[dict]:
    _enable_local_trackio(cfgs)
    import train_core

    _gpu_check()
    runs_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(prefix="small_train_") as tmp:
        for i, cfg in enumerate(cfgs, 1):
            cfg["tmp_dir"] = tmp
            print(f"\n[local] cell {i}/{len(cfgs)}: {cfg['run_id']}", flush=True)
            res = train_core.run(cfg, runs_dir)
            if res.get("traceback"):
                print(res["traceback"], file=sys.stderr)
            print("[local] " + cells.short(res), flush=True)
            if res.get("gpu_after"):
                print(f"[local] gpu after cell: {res['gpu_after']}", flush=True)
            results.append(res)
    return results


def cmd_train(args: argparse.Namespace) -> int:
    sources = cells.csv_list(args.sources)
    if not any((args.domain, sources, args.jsonl, args.domains_multiple, args.dataset_dir)):
        raise SystemExit("pass --domain, --sources, --jsonl, --domains-multiple or --dataset-dir")
    cfg = _cfg(args, domain=args.domain, sources=sources, mode=args.mode, tasks=args.tasks,
               save_model=args.save_model)
    if cfg["domains_multiple"] and not cfg["dataset_dir"]:
        directory = args.dataset_output or args.runs_dir / cfg["run_id"] / "data"
        meta = domain_mix.build(
            cfg["domains_multiple"], domain_mix.resolve_sources(cfg["domains_multiple"], halo_only=args.halo_only),
            directory, args.n_train, args.n_eval, seed=args.seed,
            limits=catalog_data.DataLimits(mode=args.data_mode, shuffle_buffer=args.shuffle_buffer,
                                          stream_timeout=args.stream_timeout, max_shards=args.max_shards,
                                          refresh=args.refresh_data), progress=not args.no_progress,
        )
        cfg["dataset_dir"] = str(Path(directory).resolve())
        catalog_data.log(f"[data] saved mixture: {cfg['dataset_dir']} counts={meta['counts']}")
    if args.prepare_only:
        if not cfg["dataset_dir"]:
            raise SystemExit("--prepare-only requires --domains-multiple or --dataset-dir")
        catalog_data.log(f"[data] prepared dataset: {cfg['dataset_dir']}")
        return 0
    if args.dataset_output and not cfg["domains_multiple"]:
        raise SystemExit("--dataset-output requires --domains-multiple")
    res = _run_cells([cfg], args.runs_dir)[0]
    print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=2, default=str))
    print(f"\nlog: {args.runs_dir / cfg['run_id'] / 'trainer_log.jsonl'}")
    print(f"tensorboard --logdir {args.runs_dir / cfg['run_id'] / 'tb'}")
    if "trackio" in (cfg.get("report_to") or []):
        print(
            "TRACKIO_DIR=small_train/runs/trackio "
            f"uv run --group local trackio show --project {LOCAL_TRACKIO_PROJECT}"
        )
    return 0 if res.get("status") == "ok" else 1


def cmd_baseline(args: argparse.Namespace) -> int:
    """Base-model benchmark scores for the cell's tasks; only tasks with no cached score run."""
    sources = cells.csv_list(args.sources)
    if not any((args.domain, sources, args.domains_multiple, args.dataset_dir)):
        raise SystemExit("pass --domain, --sources, --domains-multiple or --dataset-dir")
    cfg = _cfg(args, domain=args.domain, sources=sources, mode=args.mode, tasks=args.tasks)
    import train_core

    _, _, tasks = train_core.resolve_cell(cfg)
    if not tasks:
        raise SystemExit("no benchmark tasks for this cell; pass --tasks (e.g. gsm8k)")
    _gpu_check()
    scores = train_core.baseline(args.student, tasks, limit=args.eval_limit,
                                 batch_size=args.eval_batch_size, seed=args.seed,
                                 runs_dir=args.runs_dir)
    print(f"\nbase scores: {args.student}, limit {args.eval_limit}, seed {args.seed}")
    for task, row in scores.items():
        print(f"  {task:32s} {row['metric']}: {row['value']:.3f}")
        for name, value in sorted(row["metrics"].items()):
            if catalog_data.is_score(name, value) and name != row["metric"]:
                print(f"  {'':32s} {name}: {value:.3f}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    tag = args.tag or datetime.now(timezone.utc).strftime("local-%Y%m%dT%H%M")
    args.tag = tag
    grid: list[tuple[str | None, list[str] | None]] = []
    for d in cells.csv_list(args.domains):
        grid.append((d, None))
        if args.per_source:
            srcs, _ = catalog_data.domain_sources(d, halo_only=args.halo_only)
            if len(srcs) > 1:
                grid += [(d, [s.entry_id]) for s in srcs]
    entries = catalog_data.all_entries()
    doms = cells.csv_list(args.domains)
    for raw in [s for s in args.source_sets.split(";") if s.strip()]:
        ids = cells.csv_list(raw)
        grid.append((doms[0] if len(doms) == 1 else (entries.get(ids[0]) or {}).get("domain"), ids))
    if not grid:
        raise SystemExit("pass --domains and/or --source-sets")
    cfgs = [_cfg(args, domain=d, sources=ids, mode=m)
            for d, ids in grid for m in cells.csv_list(args.modes)]
    print(f"sweep {tag}: {len(cfgs)} cells, run one after another on the local GPU")
    results = _run_cells(cfgs, args.runs_dir)
    cells.write_report(results, tag)
    if any("trackio" in (c.get("report_to") or []) for c in cfgs):
        print(
            "TRACKIO_DIR=small_train/runs/trackio "
            f"uv run --group local trackio show --project {LOCAL_TRACKIO_PROJECT}"
        )
    return 0


def _find_run(runs_dir: Path, needle: str) -> Path:
    exact = runs_dir / needle
    if exact.is_dir():
        return exact
    hits = sorted(p for p in runs_dir.iterdir() if p.is_dir() and needle in p.name
                  and p.name != "baselines")
    if len(hits) != 1:
        raise SystemExit(f"run {needle!r}: {len(hits)} matches {[h.name for h in hits[:10]]}")
    return hits[0]


def cmd_logs(args: argparse.Namespace) -> int:
    run_dir = _find_run(args.runs_dir, args.run_id)
    log = run_dir / "trainer_log.jsonl"
    if not log.is_file():
        res = run_dir / "result.json"
        status = json.loads(res.read_text()).get("status") if res.is_file() else "?"
        raise SystemExit(f"no trainer_log.jsonl in {run_dir} (status: {status})")
    cells.print_log(run_dir.name, [json.loads(x) for x in log.read_text().splitlines()])
    print(f"\ntensorboard --logdir {run_dir / 'tb'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    results = []
    for path in sorted(args.runs_dir.glob("*/result.json")):
        res = json.loads(path.read_text())
        if args.tag and (res.get("config") or {}).get("tag") != args.tag:
            continue
        res.pop("traceback", None)
        (res.get("train") or {}).pop("loss_curve", None)
        results.append(res)
    if not results:
        print("no results" + (f" for tag {args.tag!r}" if args.tag else ""))
        return 1
    cells.write_report(results, args.tag or "local-all")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    tp = sub.add_parser("train", help="one cell")
    g = tp.add_mutually_exclusive_group()
    tp.add_argument("--domain", default="")
    g.add_argument("--sources", default="", help="comma-separated catalog entry ids")
    tp.add_argument("--mode", default="qlora", choices=cells.MODES)
    tp.add_argument("--tasks", default="", help="lm-eval tasks (default: domain evals)")
    tp.add_argument("--save-model", action="store_true")
    tp.add_argument("--domains-multiple", default="", help="comma-separated domains mixed in one training run")
    tp.add_argument("--dataset-dir", default="", help="reuse an exact saved train/eval mixture")
    tp.add_argument("--dataset-output", type=Path, help="directory for the new mixture (default: run directory/data)")
    tp.add_argument("--prepare-only", action="store_true", help="save the mixture without loading a model or using a GPU")
    _add_train_flags(tp)

    sp = sub.add_parser("sweep", help="grid, run sequentially")
    sp.add_argument("--domains", default="")
    sp.add_argument("--source-sets", default="", help="';'-separated sets of entry ids")
    sp.add_argument("--modes", default="lora,qlora")
    sp.add_argument("--per-source", action="store_true")
    _add_train_flags(sp)

    bp = sub.add_parser("baseline", help="base-model benchmark scores only (cached per task)")
    bp.add_argument("--domain", default="")
    bp.add_argument("--sources", default="")
    bp.add_argument("--mode", default="qlora", choices=cells.MODES)
    bp.add_argument("--tasks", default="", help="lm-eval tasks (default: domain evals)")
    bp.add_argument("--domains-multiple", default="", help="benchmark the union of these domains")
    bp.add_argument("--dataset-dir", default="", help="benchmark the domains of a saved mixture")
    _add_train_flags(bp)

    lp = sub.add_parser("logs", help="step table for one run")
    lp.add_argument("run_id")
    lp.add_argument("--runs-dir", type=Path, default=RUNS_DIR)

    rp = sub.add_parser("report", help="table of local results")
    rp.add_argument("--tag", default="")
    rp.add_argument("--runs-dir", type=Path, default=RUNS_DIR)

    args = p.parse_args(argv)
    return {"train": cmd_train, "baseline": cmd_baseline, "sweep": cmd_sweep, "logs": cmd_logs, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
