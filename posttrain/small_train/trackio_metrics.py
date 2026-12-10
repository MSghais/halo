"""Trackio metric helpers: perplexity twins, supervised tokens, step throughput."""

from __future__ import annotations

import math
import time
from typing import Any


def perplexity(loss: float | None) -> float | None:
    """``exp(loss)`` when finite and in range; otherwise ``None``."""
    if loss is None:
        return None
    try:
        value = float(loss)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value > 88.0:
        return None
    out = math.exp(value)
    return out if math.isfinite(out) else None


def _loss_to_perplexity_key(key: str) -> str | None:
    if key == "loss":
        return "perplexity"
    if key.endswith("_loss"):
        return f"{key[:-5]}_perplexity"
    return None


def enrich_eval_logs(logs: dict[str, Any]) -> dict[str, Any]:
    """Add ``*_perplexity`` beside every ``*_loss`` / ``loss`` key. Mutates and returns ``logs``."""
    extras: dict[str, float] = {}
    for key, value in list(logs.items()):
        twin = _loss_to_perplexity_key(key)
        if twin is None or twin in logs:
            continue
        ppl = perplexity(value if isinstance(value, (int, float)) else None)
        if ppl is not None:
            extras[twin] = ppl
    logs.update(extras)
    return logs


def enrich_train_logs(
    logs: dict[str, Any],
    *,
    tokens_per_step: int | None = None,
    tokens_seen: int | None = None,
    step_seconds: float | None = None,
    peak_mem_gb: float | None = None,
) -> dict[str, Any]:
    """Add perplexity and throughput fields to a train log dict. Mutates and returns ``logs``."""
    enrich_eval_logs(logs)
    if tokens_per_step is not None:
        logs["tokens_per_step"] = int(tokens_per_step)
    if tokens_seen is not None:
        logs["tokens_seen"] = int(tokens_seen)
    if step_seconds is not None and step_seconds > 0:
        logs["step_seconds"] = round(float(step_seconds), 4)
        if tokens_per_step is not None:
            logs["tokens_per_second"] = round(float(tokens_per_step) / step_seconds, 2)
    if peak_mem_gb is not None:
        logs["peak_mem_gb"] = round(float(peak_mem_gb), 3)
    return logs


def dataset_metric_payload(train_counts: dict[str, Any] | None) -> dict[str, int]:
    """One-shot step-0 metrics from tokenize counts."""
    counts = train_counts or {}
    out: dict[str, int] = {}
    if "tokens" in counts:
        out["dataset_tokens"] = int(counts["tokens"])
    if "supervised_tokens" in counts:
        out["dataset_supervised_tokens"] = int(counts["supervised_tokens"])
    return out


def peak_mem_gb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / 2**30


def build_metrics_callback(train_counts: dict[str, Any] | None = None):
    """TrainerCallback that enriches logs; call ``install_metrics_callback`` to wrap loss too."""
    from transformers.trainer_callback import TrainerCallback

    class MetricsEnrichCallback(TrainerCallback):
        def __init__(self, counts: dict[str, Any] | None = None):
            self._train_counts = counts
            self._tokens_seen = 0
            self._log_tokens = 0
            self._logged_dataset = False
            self._pending_dataset = dataset_metric_payload(counts)
            self._t_prev: float | None = None

        def note_supervised_tokens(self, n: int) -> None:
            self._tokens_seen += n

        def on_train_begin(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                self._t_prev = time.perf_counter()

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            if not self._logged_dataset and self._pending_dataset:
                logs.update(self._pending_dataset)
                self._logged_dataset = True
                self._pending_dataset = {}

            is_eval = any(k.startswith("eval_") and k.endswith("_loss") for k in logs) or (
                "eval_loss" in logs and "loss" not in logs
            )
            if is_eval:
                enrich_eval_logs(logs)
                mem = peak_mem_gb()
                if mem is not None:
                    logs["peak_mem_gb"] = round(mem, 3)
                return

            if "loss" not in logs:
                enrich_eval_logs(logs)
                return

            now = time.perf_counter()
            step_seconds = None if self._t_prev is None else max(now - self._t_prev, 0.0)
            self._t_prev = now
            tokens_per_step = self._tokens_seen - self._log_tokens
            self._log_tokens = self._tokens_seen
            enrich_train_logs(
                logs,
                tokens_per_step=tokens_per_step,
                tokens_seen=self._tokens_seen,
                step_seconds=step_seconds,
                peak_mem_gb=peak_mem_gb(),
            )

    return MetricsEnrichCallback(train_counts)


def install_metrics_callback(trainer, train_counts: dict[str, Any] | None = None):
    """Wrap ``compute_loss`` for supervised tokens and register the enrich callback first.

    The callback is inserted at the front of the handler so TensorBoard and Trackio
    both see perplexity / tokens / throughput on the same ``logs`` dict.
    """
    callback = build_metrics_callback(train_counts)
    original = trainer.compute_loss

    def compute_loss(model, inputs, *args, **kwargs):
        labels = inputs.get("labels") if isinstance(inputs, dict) else None
        if labels is not None:
            callback.note_supervised_tokens(int((labels != -100).sum().item()))
        return original(model, inputs, *args, **kwargs)

    trainer.compute_loss = compute_loss  # type: ignore[method-assign]
    trainer.add_callback(callback)
    handler = trainer.callback_handler
    handler.callbacks.remove(callback)
    handler.callbacks.insert(0, callback)
    return callback
