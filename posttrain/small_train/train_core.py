"""One small-model SFT cell: load data → base eval → LoRA / QLoRA / full FT → tuned eval.

Runs inside the Modal image (``modal_app.py``); also importable on any CUDA box with
torch / transformers / peft / bitsandbytes / datasets / lm-eval installed.

NOT Halo. This answers "does dataset mix X move a small model on domain Y, and by how
much compared with mix Z?" before an H100 Halo run. It does not prove Halo accepts a
YAML, and numbers here are never a submission claim.

Two signals per run, both measured base → tuned on the same student:

* ``eval_loss``: assistant-token loss on a held-out slice streamed from the *same*
  sources (in-distribution: did the model learn the data?).
* lm-eval tasks: the domain's catalog ``eval_benchmarks`` (via ``hub/benchmarks.yaml``),
  run with ``--eval-limit`` examples per task (out-of-distribution: did it help the
  benchmark we care about, and did it break anything in ``--extra-tasks``?).
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import yaml

import cells
import data as catalog_data
import domain_mix
import trackio_metrics

HERE = Path(__file__).resolve().parent
STUDENTS_PATH = HERE / "students.yaml"

DEFAULT_LR = {"lora": 2e-4, "qlora": 2e-4, "full": 2e-5}
MODES = tuple(DEFAULT_LR)


# ---------------------------------------------------------------- students


def load_students() -> dict:
    return yaml.safe_load(STUDENTS_PATH.read_text(encoding="utf-8"))


def student_spec(name: str | None) -> tuple[str, dict]:
    reg = load_students()
    name = name or reg.get("default")
    students = reg.get("students") or {}
    if name not in students:
        raise SystemExit(f"unknown student {name!r}; have {', '.join(students)}")
    return name, students[name]


def load_tokenizer(spec: dict):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        spec["model_name_or_path"], trust_remote_code=bool(spec.get("trust_remote_code"))
    )
    raw = spec.get("chat_template")
    if raw:
        path = Path(raw)
        if not path.is_absolute():
            path = catalog_data.CHECKOUT_ROOT / path
        tok.chat_template = path.read_text(encoding="utf-8")
    if tok.chat_template is None:
        raise SystemExit(f"{spec['model_name_or_path']} has no chat template; set chat_template")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(spec: dict, mode: str, *, dtype_name: str = "bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kw: dict = {
        "dtype": getattr(torch, dtype_name),
        "trust_remote_code": bool(spec.get("trust_remote_code")),
        "attn_implementation": spec.get("attn_implementation", "sdpa"),
    }
    if mode == "qlora":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        spec["model_name_or_path"], device_map={"": 0}, **kw
    )
    model.config.use_cache = False
    return model


# ---------------------------------------------------------------- tokenize + mask


def _render(tok, messages: list[dict], gen: bool) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen)


def assistant_spans(tok, messages: list[dict]) -> tuple[str, list[tuple[int, int]], bool] | None:
    """Rendered text + char spans of every assistant turn (template-agnostic).

    Span i = render(messages[:i+1]) minus render(messages[:i], add_generation_prompt).
    Templates that rewrite history (e.g. Qwen3 strips past <think>) break the prefix
    property; those rows fall back to loss on the last assistant turn only.
    """
    full = _render(tok, messages, False)
    spans: list[tuple[int, int]] = []
    consistent = True
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or i == 0:
            continue
        pre = _render(tok, messages[:i], True)
        upto = _render(tok, messages[: i + 1], False)
        if full.startswith(upto) and upto.startswith(pre) and len(upto) > len(pre):
            spans.append((len(pre), len(upto)))
        else:
            consistent = False
            break
    if consistent and spans:
        return full, spans, True
    last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=0)
    if last == 0:
        return None
    full = _render(tok, messages[: last + 1], False)
    pre = _render(tok, messages[:last], True)
    if not full.startswith(pre) or len(full) <= len(pre):
        return None
    return full, [(len(pre), len(full))], False


def encode(tok, messages: list[dict], max_length: int) -> tuple[dict | None, str]:
    hit = assistant_spans(tok, messages)
    if hit is None:
        return None, "template_mismatch"
    text, spans, consistent = hit
    enc = tok(
        text,
        return_offsets_mapping=True,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )
    labels = [
        tid if any(s <= off[0] < e for s, e in spans) else -100
        for tid, off in zip(enc["input_ids"], enc["offset_mapping"])
    ]
    if all(lab == -100 for lab in labels):
        return None, "truncated_before_answer"
    row = {
        "input_ids": enc["input_ids"],
        "attention_mask": [1] * len(enc["input_ids"]),
        "labels": labels,
    }
    return row, ("ok" if consistent else "masked_last_turn_only")


def encode_all(tok, rows: list[dict], max_length: int, *, desc: str = "",
               progress: bool = False) -> tuple[list[dict], dict]:
    from tqdm.auto import tqdm

    out: list[dict] = []
    counts: dict = {}
    source_counts: dict[str, int] = {}
    sup = tot = 0
    for r in tqdm(rows, desc=f"  tokenize {desc}", unit="row", disable=not progress,
                  leave=False, dynamic_ncols=True):
        enc, why = encode(tok, r["messages"], max_length)
        counts[why] = counts.get(why, 0) + 1
        if enc is None:
            continue
        out.append(enc)
        if r.get("source"):
            source_counts[r["source"]] = source_counts.get(r["source"], 0) + 1
        tot += len(enc["labels"])
        sup += sum(lab != -100 for lab in enc["labels"])
    counts["kept"] = len(out)
    counts["tokens"] = tot
    counts["supervised_tokens"] = sup
    counts["sources"] = source_counts
    return out, counts


# ---------------------------------------------------------------- step logging


def _fmt_train(state, logs: dict) -> str | None:
    """One readable line per Trainer train-log event (step or end-of-training summary)."""
    step = f"step {state.global_step:>{len(str(state.max_steps or 0))}}/{state.max_steps}"
    if "loss" in logs:
        parts = [step, f"epoch {logs.get('epoch', 0):.2f}", f"loss {logs['loss']:.4f}"]
        if "learning_rate" in logs:
            parts.append(f"lr {logs['learning_rate']:.2e}")
        if "grad_norm" in logs:
            parts.append(f"grad_norm {logs['grad_norm']:.3f}")
        return "[train] " + " | ".join(parts)
    if "train_runtime" in logs:
        return (f"[train] done: {logs['train_runtime']:.0f}s, "
                f"{logs.get('train_steps_per_second', 0):.2f} steps/s, "
                f"mean loss {logs.get('train_loss', float('nan')):.4f}")
    return None


def step_log_callback(progress: bool, eval_names: list[str]):
    """Trainer callback: training tqdm bar (if progress) + one readable line per log event.

    The Trainer logs each eval set separately; they are merged into one [eval] line once
    every set in eval_names has reported. All output goes through tqdm.write so it never
    lands on a progress-bar line.
    """
    from tqdm.auto import tqdm
    from transformers.trainer_callback import ProgressCallback, TrainerCallback

    base = ProgressCallback if progress else TrainerCallback

    class StepLog(base):  # type: ignore[misc, valid-type]
        pending: dict[str, float] = {}

        def _out(self, line: str) -> None:
            if progress:
                tqdm.write(line)
            else:
                print(line, flush=True)

        # No per-eval-set prediction bars (one tiny bar per source is noise).
        def on_prediction_step(self, args, state, control, eval_dataloader=None, **kwargs):
            return

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            evals = {k[5:-5]: v for k, v in logs.items()
                     if k.startswith("eval_") and k.endswith("_loss")}
            if evals:
                self.pending.update(evals)
                if all(n in self.pending for n in eval_names):
                    when = (f"step {state.global_step}/{state.max_steps}" if state.max_steps
                            else "before training")
                    self._out(f"[eval]  {when} | " + " | ".join(
                        f"{n} {self.pending[n]:.4f}" for n in eval_names))
                    self.pending = {}
                return
            line = _fmt_train(state, logs)
            if line:
                self._out(line)

    return StepLog()


# ---------------------------------------------------------------- lm-eval


def usable_lm_tasks(tasks: list[str]) -> list[str]:
    """Drop tasks whose dataset cannot be loaded (datasets>=4 rejects loading scripts)."""
    from lm_eval.tasks import TaskManager

    if not tasks:
        return []
    manager = TaskManager(include_path=str(catalog_data.ROOT / "hub" / "tasks"))
    ok: list[str] = []
    for task in tasks:
        try:
            with catalog_data.allow_hub_download():
                manager.load([task])
        except Exception as exc:  # noqa: BLE001 — one broken task must not abort the cell
            catalog_data.log(f"[lm-eval] skip {task}: {type(exc).__name__}: {exc}")
            continue
        ok.append(task)
    return ok


def logging_tqdm(base, task: str, *, min_interval: float = 5.0):
    """A tqdm that writes an ``[lm-eval]`` line instead of redrawing one bar.

    The launcher keeps only those lines. A bar that rewrites itself with a carriage
    return never reaches the terminal.
    """

    class LoggingTqdm(base):
        def __init__(self, iterable=None, *args, **kwargs):
            # A disabled bar returns from update() without counting, so the count lives here.
            self._desc = kwargs.get("desc") or "eval"
            self._task = task
            self._min_interval = min_interval
            kwargs["disable"] = True
            super().__init__(iterable, *args, **kwargs)
            self._count = self.n
            self._total = self.total or 0
            self._t0 = time.time()
            self._logged_at = 0.0
            self._report(force=True)

        def __iter__(self):
            # A disabled bar walks the iterable and never calls update().
            if self.iterable is None:
                return super().__iter__()
            for obj in self.iterable:
                yield obj
                self.update(1)

        def update(self, n=1):
            super().update(n)
            self._count += n
            self._report(force=bool(self._total) and self._count >= self._total)
            return True

        def _report(self, force: bool = False) -> None:
            now = time.time()
            if not force and now - self._logged_at < self._min_interval:
                return
            self._logged_at = now
            elapsed = now - self._t0
            rate = self._count / elapsed if elapsed > 0 and self._count else 0
            pace = ""
            if rate > 0:
                pace = f" {1 / rate:.1f}s/it" if rate < 1 else f" {rate:.1f}/s"
            denom = str(self._total) if self._total else "?"
            catalog_data.log(
                f"[lm-eval] {self._task}: {self._desc} {self._count}/{denom}{pace}")

    return LoggingTqdm


@contextmanager
def _eval_progress(task: str):
    """Route this task's lm-eval bars through ``logging_tqdm``, then restore them."""
    import lm_eval.api.model as model_api
    import lm_eval.models.huggingface as hf_model

    saved = [(mod, mod.tqdm) for mod in (model_api, hf_model)]
    for mod, base in saved:
        mod.tqdm = logging_tqdm(base, task)
    try:
        yield
    finally:
        for mod, base in saved:
            mod.tqdm = base


def lm_eval_model(model, tok, tasks: list[str], *, limit: int, batch_size: int, seed: int) -> dict:
    """lm-eval on an in-memory model, one task per call. Returns {task: {metric, value, metrics}}.

    One call per task keeps a score independent of the other tasks requested, so a base
    score cached per task is the one a combined run would give.
    """
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    tasks = usable_lm_tasks(tasks)
    if not tasks:
        catalog_data.log("[lm-eval] no loadable tasks; skipping")
        return {}
    bench = catalog_data.load_benchmarks()
    if any((bench.get(t) or {}).get("unsafe_code") for t in tasks):
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    model.config.use_cache = True
    model.eval()
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=batch_size)
    manager = TaskManager(include_path=str(catalog_data.ROOT / "hub" / "tasks"))
    out: dict = {}
    try:
        for task in tasks:
            spec = bench.get(task) or {}
            started = time.time()
            try:
                hf_path = spec.get("hf_dataset")
                if hf_path:
                    catalog_data.load_logged_dataset(
                        task, hf_path, spec.get("config"), spec.get("split") or "test",
                    )
                else:
                    catalog_data.log(f"[data] {task}: no Hub id in benchmarks.yaml; "
                                     "lm-eval will load it")
                catalog_data.log(f"[lm-eval] {task}: scoring"
                                 + (f" {limit} rows" if limit else ""))
                with catalog_data.allow_hub_download(), _eval_progress(task):
                    res = lm_eval.simple_evaluate(
                        model=lm,
                        tasks=[task],
                        task_manager=manager,
                        limit=limit or None,
                        apply_chat_template=True,
                        fewshot_as_multiturn=True,
                        random_seed=seed,
                        numpy_random_seed=seed,
                        torch_random_seed=seed,
                        fewshot_random_seed=seed,
                        confirm_run_unsafe_code=bool((bench.get(task) or {}).get("unsafe_code")),
                        log_samples=False,
                    )
            except Exception as exc:  # noqa: BLE001 — one missing dataset must not abort the other tasks
                catalog_data.log(f"[lm-eval] skip {task} after {time.time() - started:.1f}s: "
                                 f"{type(exc).__name__}: {exc}")
                continue
            for name, metrics in (res.get("results") or {}).items():
                key, val = catalog_data.headline_metric(name, metrics)
                out[name] = {
                    "metric": key,
                    "value": val,
                    "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
                }
                shown = f"{val:.3f}" if isinstance(val, float) else val
                catalog_data.log(f"[lm-eval] {name} {key}={shown} in {time.time() - started:.1f}s")
            # One task's logits are not the next task's problem. Weights stay; the cache goes.
            _cuda_gc()
    finally:
        del lm
        model.config.use_cache = False
        _cuda_gc()
    return out


# Part of the base-score cache key: a change to how scores are produced invalidates them.
LM_EVAL_SOURCE = inspect.getsource(lm_eval_model)


def baseline_key(spec: dict, *, limit: int, batch_size: int, seed: int) -> str:
    """Digest of every input a base score depends on besides its task: model, evaluator, task files."""
    import lm_eval

    digest = hashlib.sha256(json.dumps([
        {k: spec.get(k) for k in ("model_name_or_path", "revision", "chat_template", "trust_remote_code")},
        limit, batch_size, seed, getattr(lm_eval, "__version__", "?"), LM_EVAL_SOURCE,
    ]).encode())
    for path in sorted((catalog_data.ROOT / "hub" / "tasks").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(catalog_data.ROOT)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def baseline(student: str | None, tasks: list[str], *, limit: int, batch_size: int, seed: int,
             runs_dir: Path) -> dict:
    """Base-model lm-eval, cached per task under runs_dir/baselines; evaluates only the tasks missing there."""
    if not tasks:
        return {}
    student, spec = student_spec(student)
    root = runs_dir / "baselines" / student / baseline_key(spec, limit=limit, batch_size=batch_size, seed=seed)
    scores: dict = {}
    missing = []
    for task in tasks:
        path = root / f"{task}.json"
        if path.is_file():
            scores.update(json.loads(path.read_text())["results"])
        else:
            missing.append(task)
    catalog_data.log(f"[lm-eval] base {student}: {len(tasks) - len(missing)} task(s) cached, "
                     f"evaluating {missing or 'none'}")
    bench = catalog_data.load_benchmarks()
    for task in missing:
        row = bench.get(task) or {}
        label = catalog_data.describe_dataset(row) or "lm-eval built-in"
        nbytes = catalog_data.dataset_cache_bytes(row.get("hf_dataset") or "")
        state = f"cache {catalog_data.format_mb(nbytes)}" if nbytes else "not cached"
        catalog_data.log(f"[data] {task}: {label} — {state}")
    if not missing:
        return scores
    tok = load_tokenizer(spec)
    model = load_model(spec, "lora")  # plain bf16 load
    try:
        root.mkdir(parents=True, exist_ok=True)
        for task in missing:
            results = lm_eval_model(model, tok, [task], limit=limit, batch_size=batch_size, seed=seed)
            if results:  # a task that failed to load is retried next time, not cached as empty
                (root / f"{task}.json").write_text(json.dumps(
                    {"student": student, "task": task, "limit": limit, "seed": seed, "results": results},
                    indent=2) + "\n")
            scores.update(results)
        return scores
    finally:
        # The training load must not sit on top of this base-model copy.
        detach_model(model)
        model = None
        del tok
        _cuda_gc()


def log_eval_arms_to_trackio(cfg: dict, result: dict) -> None:
    """Log base and tuned evals as two one-point runs, which Trackio draws as bars."""
    import inspect

    import trackio

    trackio_name = cfg.get("trackio_name") or cells.trackio_run_name(cfg)
    init_kw = {
        "project": cfg.get("project", "halo-small-train"),
        "name": None,  # filled per arm
        "config": None,  # filled per arm
        "space_id": None,
        "embed": False,
        "auto_log_gpu": False,
        "auto_log_cpu": False,
    }
    accepted = inspect.signature(trackio.init).parameters
    for arm, values in cells.eval_arms(result).items():
        if not values:
            continue
        init_kw["name"] = f"{trackio_name}_{arm}"
        init_kw["config"] = cells.trackio_run_config(cfg, arm=arm, student=result.get("student"))
        trackio.init(**{k: v for k, v in init_kw.items() if k in accepted})
        trackio.log(values, step=0)
        trackio.finish()


def _install_domain_trackio(trainer, cfg: dict, student: str | None) -> None:
    """Stamp ``domain`` / ``student`` / ``mode`` / ``arm=train`` onto the Trainer Trackio run.

    Transformers' TrackioCallback writes config on the first ``log``; a subclass updates
    the run config in ``setup`` so Group-by domain includes train and held-out curves.
    """
    try:
        from transformers.integrations import TrackioCallback
    except ImportError:
        return

    run_config = cells.trackio_run_config(cfg, arm="train", student=student)

    class DomainTrackioCallback(TrackioCallback):
        def setup(self, args, state, model, **kwargs):
            super().setup(args, state, model, **kwargs)
            if state.is_world_process_zero:
                self._trackio.config.update(run_config)

    for cb in list(trainer.callback_handler.callbacks):
        if isinstance(cb, TrackioCallback):
            trainer.remove_callback(cb)
    trainer.add_callback(DomainTrackioCallback())


def _cuda_gc() -> None:
    """Two collects: the first breaks cycles, the second frees tensors those cycles owned."""
    gc.collect()
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def _gpu_mem() -> str:
    try:
        import torch
    except ImportError:
        return "no torch"
    if not torch.cuda.is_available():
        return "no cuda"
    free, total = torch.cuda.mem_get_info()
    alloc = torch.cuda.memory_allocated()
    return f"alloc {alloc / 2**30:.2f} GiB, free {free / 2**30:.2f}/{total / 2**30:.2f} GiB"


def log_mem(where: str) -> None:
    catalog_data.log(f"[mem] {where}: {_gpu_mem()}")


def release_cuda() -> str:
    """Drop cyclic leftovers and return the caching allocator to the driver. Call between cells."""
    _cuda_gc()
    return _gpu_mem()


def needs_merged_model(cfg: dict, run_lm_eval: bool) -> bool:
    """The fresh bf16 copy is loaded only when a later step reads the tuned weights."""
    return bool(cfg.get("save_model")) or run_lm_eval


def detach_model(model) -> None:
    """Remove dispatch hooks and grads so the next `model = None` can free the weights."""
    try:
        import torch
    except ImportError:
        return
    if not isinstance(model, torch.nn.Module):
        return
    from accelerate.hooks import remove_hook_from_submodules

    remove_hook_from_submodules(model)
    model.zero_grad(set_to_none=True)


def detach_trainer(trainer):
    """Drop the optimizer, dataloaders and accelerator copies. Returns the live model.

    The caller still holds `trainer` until it assigns that name to None; this only
    clears the fields that would keep GPU memory alive afterwards.
    """
    model = getattr(trainer, "model", None)
    trainer.model = None
    trainer.model_wrapped = None
    opt = getattr(trainer, "optimizer", None)
    trainer.optimizer = None
    trainer.lr_scheduler = None
    if opt is not None:
        opt.state.clear()
    trainer.train_dataset = None
    trainer.eval_dataset = None
    if getattr(trainer, "_eval_dataloaders", None) is not None:
        trainer._eval_dataloaders = None
    accel = getattr(trainer, "accelerator", None)
    if accel is not None:
        accel.free_memory()
    return model


# ---------------------------------------------------------------- one cell


def resolve_cell(cfg: dict) -> tuple[list, list[str], list[str]]:
    """(sources, skipped, lm-eval tasks) for a cell config; logs the eval benchmarks with no lm-eval task."""
    if cfg.get("dataset_dir"):
        meta = domain_mix.manifest(cfg["dataset_dir"])
        sources = [catalog_data.Source(**source) for source in meta["sources"]]
        skipped = []
    elif cfg.get("jsonl"):
        sources, skipped = [], []
    elif cfg.get("sources"):
        sources = catalog_data.sources_by_ids(cfg["sources"])
        skipped = []
    else:
        sources, skipped = catalog_data.domain_sources(cfg["domain"], halo_only=cfg.get("halo_only", False))
    tasks, skipped_benchmarks = catalog_data.cell_tasks(
        cfg.get("domain"), sources, cfg.get("tasks") or [], cfg.get("extra_tasks") or [])
    if cfg.get("domains_multiple") and not cfg.get("tasks"):
        tasks, skipped_benchmarks = [], []
        for domain in cfg["domains_multiple"]:
            found, missed = catalog_data.cell_tasks(domain, [], extra=cfg.get("extra_tasks") or [])
            tasks.extend(task for task in found if task not in tasks)
            skipped_benchmarks.extend(missed)
    for reason in skipped_benchmarks:
        catalog_data.log(f"[lm-eval] skip benchmark {reason}")
    return sources, skipped, tasks


def run(cfg: dict, runs_dir: Path) -> dict:
    """Train + evaluate one cell. Always writes runs_dir/<run_id>/result.json."""
    run_dir = runs_dir / cfg["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {
        "schema": "halo-small-train/v1",
        "claim": False,
        "status": "running",
        "config": cfg,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    t0 = time.time()
    # Survives the traceback of a failed cell, so the finally below can still free the GPU
    # after that frame is gone.
    gpu: dict = {"model": None, "trainer": None}
    try:
        _run(cfg, runs_dir, result, gpu)
        result["status"] = "ok"
    except BaseException as exc:  # noqa: BLE001 — record, then let the caller decide
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        # SystemExit is the data loader refusing a cell; the message is the whole report.
        if not isinstance(exc, SystemExit):
            result["traceback"] = traceback.format_exc()[-4000:]
    finally:
        release_gpu(gpu)
        result["gpu_after"] = _gpu_mem()
        catalog_data.log(f"[mem] cell done: {result['gpu_after']}")
    result["elapsed_sec"] = round(time.time() - t0, 1)
    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


def release_gpu(gpu: dict) -> None:
    """Free a cell's trainer and model. Safe to call again once the dict is cleared."""
    trainer = gpu.get("trainer")
    model = gpu.get("model")
    gpu["trainer"] = None
    gpu["model"] = None
    if trainer is not None:
        extra = detach_trainer(trainer)
        trainer = None
        if model is None:
            model = extra
        else:
            extra = None
    if model is not None:
        detach_model(model)
        model = None
    _cuda_gc()


def _run(cfg: dict, runs_dir: Path, result: dict, gpu: dict) -> None:
    import torch
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    mode = cfg["mode"]
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    student, spec = student_spec(cfg.get("student"))
    seed = int(cfg.get("seed", 0))
    sources, skipped, tasks = resolve_cell(cfg)
    jsonl = cfg.get("jsonl")
    result.update({"student": student, "model": spec["model_name_or_path"],
                   "sources": [s.entry_id for s in sources] if sources else ([f"jsonl:{jsonl}"] if jsonl else []),
                   "skipped_sources": skipped,
                   "lm_eval_tasks": tasks})

    progress = bool(cfg.get("progress"))
    log = catalog_data.log
    eval_only = not sources and not jsonl and bool(tasks)
    run_lm_eval = bool(tasks) and (eval_only or not cfg.get("skip_lm_eval"))
    if eval_only:
        shown = "eval only (no train sources)"
    elif run_lm_eval:
        shown = str(tasks)
    else:
        shown = "skipped"
    src_count = len(sources) if sources else (1 if jsonl else 0)
    log(f"[cell] {cfg['run_id']}: student {student} ({spec['model_name_or_path']}), mode {mode}, "
        f"{src_count} source(s), lm-eval {shown}")
    if eval_only:
        log(f"[cell] {cfg.get('domain') or 'this cell'} has no train sources; "
            "scoring the base model. A benchmark that is not cached is downloaded.")
        base_scores = baseline(student, tasks, limit=cfg["eval_limit"],
                               batch_size=cfg.get("eval_batch_size", 16), seed=seed,
                               runs_dir=runs_dir)
        result["note"] = "no train sources; base-model benchmarks only"
        result["lm_eval"] = {
            "limit": cfg["eval_limit"],
            "eval_only": True,
            "tasks": catalog_data.compare_scores(base_scores, {}),
        }
        return
    if not sources and not jsonl:
        raise SystemExit("no trainable sources resolved and no eval tasks")

    # ---- data
    if cfg.get("dataset_dir"):
        train_rows, eval_rows, meta = domain_mix.load(cfg["dataset_dir"])
        stats = meta["per_source"]
        result["dataset_manifest"] = meta
        log(f"[data] frozen mixture: {len(train_rows)} train + {len(eval_rows)} held-out rows")
    elif jsonl:
        log(f"[data] loading {cfg['n_train']} train + {cfg['n_eval']} held-out rows "
            f"from jsonl {jsonl}")
        train_rows, eval_rows, stats = catalog_data.load_jsonl_mix(
            jsonl, cfg["n_train"], cfg["n_eval"], seed=seed,
        )
    else:
        log(f"[data] loading {cfg['n_train']} train + {cfg['n_eval']} held-out rows "
            f"from {len(sources)} source(s)")
        limits = catalog_data.DataLimits(
            mode=cfg.get("data_mode", "auto"),
            shuffle_buffer=cfg.get("shuffle_buffer", 5000),
            stream_timeout=cfg.get("stream_timeout", 120.0),
            max_shards=cfg.get("max_shards", 1),
            refresh=bool(cfg.get("refresh_data")),
        )
        train_rows, eval_rows, stats = catalog_data.load_mix(
            sources, cfg["n_train"], cfg["n_eval"], seed=seed, limits=limits, progress=progress,
        )
    result["overlap"] = catalog_data.check_overlap(
        cfg.get("domains_multiple") or catalog_data.eval_domains(cfg.get("domain"), sources),
        train_rows + eval_rows)
    # Benchmark tables are copied into the report; drop the datasets before tokenising.
    gc.collect()
    log(f"[data] tokenizer {spec['model_name_or_path']}")
    tok = load_tokenizer(spec)
    tok.padding_side = "right"
    train_ds, train_counts = encode_all(tok, train_rows, cfg["max_length"], desc="train",
                                        progress=progress)
    eval_ds, eval_counts = encode_all(tok, eval_rows, cfg["max_length"], desc="held-out",
                                      progress=progress)
    log(f"[data] tokenized: train {train_counts}, held-out {eval_counts}")
    result["data"] = {"per_source": stats, "train": train_counts, "eval": eval_counts}
    if not train_ds or not eval_ds:
        raise RuntimeError(f"no usable rows after tokenisation: {result['data']}")
    if cfg.get("dataset_dir"):
        for name, counts in (("train", train_counts), ("eval", eval_counts)):
            missing = {source.entry_id for source in sources} - set(counts["sources"])
            if missing:
                raise RuntimeError(f"{name}: no supervised tokens for {sorted(missing)}; "
                                   "increase --max-length or select shorter examples")
    # Held-out sets the Trainer evaluates every eval_steps: the whole mix, plus each
    # source alone when there are several (which source does the mix actually learn?).
    eval_sets: dict[str, list[dict]] = {"heldout": eval_ds}
    if len(sources) > 1:
        for src in sources:
            part, _ = encode_all(
                tok, [r for r in eval_rows if r["source"] == src.entry_id], cfg["max_length"]
            )
            if part:
                eval_sets[src.entry_id] = part
    del train_rows, eval_rows
    gc.collect()

    # ---- lm-eval baseline (cached; sweep pre-warms it)
    base_scores = {}
    if run_lm_eval:
        log(f"[lm-eval] base model on {tasks} (limit {cfg['eval_limit']}; cached after first run)")
        base_scores = baseline(student, tasks, limit=cfg["eval_limit"],
                               batch_size=cfg.get("eval_batch_size", 16), seed=seed,
                               runs_dir=runs_dir)

    # ---- model
    log(f"[model] loading {spec['model_name_or_path']} for {mode}"
        + (" (4-bit NF4)" if mode == "qlora" else ""))
    log_mem("before model load")
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = None
    trainer = None
    # Full FT keeps fp32 master weights (bf16 autocast); adapters train on a bf16/4-bit base.
    full_fp32 = mode == "full" and not cfg.get("full_bf16")
    model = load_model(spec, mode, dtype_name="float32" if full_fp32 else "bfloat16")
    gpu["model"] = model
    log_mem("model loaded")
    if mode in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if mode == "qlora":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        model = get_peft_model(model, LoraConfig(
            r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.05,
            target_modules=spec.get("lora_target_modules", "all-linear"), task_type="CAUSAL_LM",
        ))
        gpu["model"] = model
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    bs, ga = cfg["batch_size"], cfg["grad_accum"]
    steps_per_epoch = math.ceil(len(train_ds) / (bs * ga))
    total_steps = cfg["max_steps"] if cfg["max_steps"] > 0 else math.ceil(steps_per_epoch * cfg["epochs"])
    lr = cfg["lr"] or DEFAULT_LR[mode]
    run_dir = runs_dir / cfg["run_id"]
    eval_steps = max(1, total_steps // max(1, cfg.get("eval_points", 5)))
    report_to = [r for r in cfg.get("report_to") or ["tensorboard"] if r and r != "none"]
    trackio_name = cfg.get("trackio_name") or cells.trackio_run_name(cfg)
    cfg["trackio_name"] = trackio_name
    if "trackio" in report_to and (cfg.get("trackio_run") or "stable") == "stable":
        cells.replace_trackio_runs(
            cfg.get("project", "halo-small-train"),
            [trackio_name, f"{trackio_name}_base", f"{trackio_name}_tuned"],
        )
    # Plain transformers Trainer: it logs loss / learning_rate / grad_norm / epoch every
    # logging_steps and eval_<set>_loss every eval_steps to stdout (disable_tqdm →
    # PrinterCallback, streamed by `modal run`), TensorBoard and/or Trackio, and
    # trainer.state.log_history (saved as trainer_log.jsonl).
    # TensorBoard dir: `logging_dir` on transformers 4.x, env var on 5.x (arg removed).
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(run_dir / "tb")
    arg_kw = dict(
        output_dir=str(Path(cfg.get("tmp_dir") or "/tmp") / cfg["run_id"]),
        run_name=trackio_name,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs,
        gradient_accumulation_steps=ga,
        learning_rate=lr,
        num_train_epochs=cfg["epochs"],
        max_steps=cfg["max_steps"] if cfg["max_steps"] > 0 else -1,
        lr_scheduler_type=cfg.get("lr_scheduler", "cosine"),
        warmup_steps=max(1, int(cfg.get("warmup_ratio", 0.03) * total_steps)),
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # 8-bit paged AdamW for QLoRA and for bf16 full FT (small GPUs); else plain AdamW.
        optim="paged_adamw_8bit" if mode == "qlora" or (mode == "full" and not full_fp32) else "adamw_torch",
        logging_steps=cfg.get("logging_steps") or max(1, total_steps // 50),
        logging_first_step=True,
        logging_dir=str(run_dir / "tb"),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="no",
        report_to=report_to or "none",
        project=cfg.get("project", "halo-small-train"),
        # transformers 4.57 defaults this to "trackio", which deploys a PUBLIC HF Space
        # and syncs metrics to it. None keeps Trackio as local SQLite on the hf-cache volume.
        trackio_space_id=None,
        disable_tqdm=not progress,
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    accepted = inspect.signature(TrainingArguments).parameters
    args = TrainingArguments(**{k: v for k, v in arg_kw.items() if k in accepted})
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_sets,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100,
                                             pad_to_multiple_of=8),
        processing_class=tok,
    )
    gpu["trainer"] = trainer
    from transformers.trainer_callback import PrinterCallback, ProgressCallback

    trainer.remove_callback(PrinterCallback)
    trainer.remove_callback(ProgressCallback)
    trainer.add_callback(step_log_callback(progress, list(eval_sets)))
    # Enrich before Trackio/TensorBoard so both see perplexity / tokens / throughput.
    trackio_metrics.install_metrics_callback(trainer, train_counts)
    if "trackio" in report_to:
        _install_domain_trackio(trainer, cfg, result.get("student") or cfg.get("student"))
    log(f"[train] {len(train_ds)} rows, {total_steps} steps × batch {bs * ga}, lr {lr}, "
        f"trainable {trainable / 1e6:.1f}M / {total / 1e6:.0f}M params; held-out sets "
        f"{', '.join(f'{k}={len(v)}' for k, v in eval_sets.items())} every {eval_steps} steps")
    log("[eval] held-out loss before training")
    base_metrics = trainer.evaluate()  # step 0 point on every curve
    # Eval logits (the 130k-vocab head on MiniCPM) stay in the caching allocator until asked back.
    _cuda_gc()
    log_mem("after base eval")
    t_train = time.time()
    train_out = trainer.train()
    train_sec = time.time() - t_train
    _cuda_gc()
    log_mem("after train")
    log("[eval] held-out loss after training")
    tuned_metrics = trainer.evaluate()
    _cuda_gc()
    log_mem("after tuned eval")
    # train() resets log_history, so the pre-training eval is re-added as step 0.
    with (run_dir / "trainer_log.jsonl").open("w") as f:
        for h in [{**base_metrics, "step": 0}, *trainer.state.log_history]:
            f.write(json.dumps(h) + "\n")
    curve = [
        {k: (round(v, 6) if isinstance(v, float) else v) for k, v in h.items()
         if k in ("step", "loss", "learning_rate", "grad_norm")}
        for h in trainer.state.log_history
        if "loss" in h
    ]
    result["train"] = {
        "mode": mode,
        "lr": lr,
        "steps": trainer.state.global_step,
        "eval_steps": eval_steps,
        "effective_batch": bs * ga,
        "epochs_seen": round(trainer.state.global_step * bs * ga / len(train_ds), 3),
        "train_loss": round(train_out.training_loss, 4),
        "train_sec": round(train_sec, 1),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 3),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "report_to": report_to,
        "log_path": str(run_dir / "trainer_log.jsonl"),
        "loss_curve": curve,
    }
    heldout = {}
    for name, part in eval_sets.items():
        b = base_metrics[f"eval_{name}_loss"]
        t = tuned_metrics[f"eval_{name}_loss"]
        heldout[name] = {"base": round(b, 4), "tuned": round(t, 4), "delta": round(t - b, 4),
                         "delta_pct": round(100 * (t - b) / b, 2), "n_examples": len(part)}
    result["eval_loss"] = {**heldout["heldout"],
                           "base_precision": "nf4" if mode == "qlora" else ("fp32" if full_fp32 else "bf16")}
    result["heldout_by_source"] = {k: v for k, v in heldout.items() if k != "heldout"}

    el = result["eval_loss"]
    log(f"[eval] held-out loss {el['base']:.4f} → {el['tuned']:.4f} ({el['delta_pct']:+.1f}%)")
    # Optimizer state and the eval dataloaders are done. Weights stay in gpu["model"].
    detach_trainer(trainer)
    gpu["trainer"] = None
    trainer = None
    _cuda_gc()
    log_mem("trainer released")
    # A second full-weight copy is only needed when something still reads the tuned model.
    # Loading it on a 4 GB GPU, on top of the training weights, is what OOMs the next cell.
    if needs_merged_model(cfg, run_lm_eval):
        if mode == "lora":
            model = model.merge_and_unload()
            gpu["model"] = model
        elif mode == "qlora":
            # Merging into nf4 weights is lossy; merge into a fresh bf16 base instead so the
            # tuned score is comparable with the bf16 baseline. The 4-bit copy goes first.
            from peft import PeftModel

            adapter_dir = Path(cfg.get("tmp_dir") or "/tmp") / cfg["run_id"] / "adapter"
            model.save_pretrained(adapter_dir)
            detach_model(model)
            model = None
            gpu["model"] = None
            _cuda_gc()
            log_mem("4-bit weights released")
            model = PeftModel.from_pretrained(load_model(spec, "lora"), adapter_dir).merge_and_unload()
            gpu["model"] = model
            log_mem("merged bf16 loaded")
        else:
            model = model.to(torch.bfloat16)
            gpu["model"] = model
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if cfg.get("save_model"):
            out = runs_dir / cfg["run_id"] / "model"
            model.save_pretrained(out)
            tok.save_pretrained(out)
            result["model_dir"] = str(out)
        if run_lm_eval:
            log(f"[lm-eval] tuned model on {tasks} (limit {cfg['eval_limit']})")
            tuned_scores = lm_eval_model(model, tok, tasks, limit=cfg["eval_limit"],
                                         batch_size=cfg.get("eval_batch_size", 16), seed=seed)
            result["lm_eval"] = {
                "limit": cfg["eval_limit"],
                "tasks": catalog_data.compare_scores(base_scores, tuned_scores),
            }
    else:
        log("[model] no lm-eval and no save; training weights released with the cell")
    del train_ds, eval_ds, eval_sets, tok
    if "trackio" in report_to:
        log_eval_arms_to_trackio(cfg, result)
