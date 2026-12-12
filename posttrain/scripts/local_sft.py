#!/usr/bin/env python3
"""Self-contained local SFT smoke (LoRA, 4-bit optional) for a 4–8 GB GPU.

NOT Halo. A stand-in that reads the same Halo YAML (model_name_or_path, dataset,
conversation_field, assistant_message_template, chat_template, lora_*, ...) so the
model, chat template, loss masking, dataset train/test slices, and LoRA targets can
be checked before spending Modal credits. Does not prove Halo accepts the YAML.
No imports from Halo; reads track configs through posttrain/layout.py.

    
    uv sync --group local
    # CPU: template + tiny train/test dataset check
    uv run --group local python scripts/local_sft.py \
        --config sft_path_check_minicpm.yaml --template-only
    # Ministral Base jinja (checkout-relative chat_template path)
    uv run --group local python scripts/local_sft.py \
        --config sft_path_check.yaml --template-only
    # Small GPU: 4-bit LoRA smoke (needs local-gpu group).
    # Writes trackio-halo (project halo-competition-local): loss, perplexity,
    # tokens_seen, throughput, peak_mem_gb, held-out eval before/after.
    # --no-trackio skips the database.
    uv sync --group local --group local-gpu
    uv run --group local --group local-gpu python scripts/local_sft.py \
        --config sft_path_check_minicpm.yaml --steps 10 --max-length 384 --load-4bit
    TRACKIO_DIR=trackio-halo uv run --group local trackio show --project halo-competition-local
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "small_train"))

from posttrain.launch import trackio_run_name  # noqa: E402
from posttrain.layout import POSTTRAIN_DIR, checkout_file, load_track  # noqa: E402
import trackio_metrics  # noqa: E402

# Keep smoke runs in their own project beside the Modal mirror.
TRACKIO_LOCAL_DIR = Path(os.environ.get("TRACKIO_PULL_DIR") or POSTTRAIN_DIR / "trackio-halo")
TRACKIO_PROJECT = "halo-competition-local"
END_MARKER_DEFAULT = "<|im_end|>"


def load_cfg(config: str, track: str | None) -> tuple[dict, Path]:
    """Load a track YAML: flat names, generated/foo.yaml, or a checkout-relative path."""
    try:
        path = load_track(track).config_path(config)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    return yaml.safe_load(path.read_text()), path


def load_sidecar_meta(cfg_path: Path) -> dict:
    """compose_config.py sidecar beside the YAML, when present (domain / student_id)."""
    meta_path = cfg_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def resolve_chat_template_path(raw: str | None) -> Path | None:
    """Map a checkout-relative (or absolute) .jinja chat_template onto the local checkout."""
    if not raw:
        return None
    s = raw.strip()
    if s.endswith((".jinja", ".jinja2", ".j2")):
        local = checkout_file(s)
        if not local.is_file():
            sys.exit(f"chat_template file not found: {raw} (resolved {local})")
        return local
    return None


def apply_yaml_chat_template(tok, cfg: dict) -> None:
    """Stamp tokenizer.chat_template from YAML when Base ships none (or for local jinja check)."""
    raw = cfg.get("chat_template")
    if not raw:
        return
    path = resolve_chat_template_path(raw)
    if path is not None:
        tok.chat_template = path.read_text(encoding="utf-8")
        print(f"chat_template: loaded {path}")
        return
    # Inline jinja string (Halo allows this when the value is not a .jinja path).
    tok.chat_template = raw
    print("chat_template: applied inline string from YAML")


def resolve_end_marker(explicit: str | None, marker: str, tok) -> str:
    if explicit is not None:
        return explicit
    if marker == "[/INST]":
        return tok.eos_token or "</s>"
    return END_MARKER_DEFAULT


def _dataset_ref(cfg: dict) -> str:
    ds_ref = cfg["dataset"]
    return ds_ref[0] if isinstance(ds_ref, list) else ds_ref


def _guess_test_split(train_split: str) -> str | None:
    """Hub UltraChat uses train_sft / test_sft; otherwise None → holdout from train stream."""
    if train_split.endswith("_sft") and train_split.startswith("train"):
        return "test" + train_split[len("train") :]  # train_sft -> test_sft
    if train_split in ("train", "training"):
        return "test"
    return None


def stream_split_examples(cfg: dict, split: str, n: int) -> list:
    from datasets import load_dataset

    name, _, _ = _dataset_ref(cfg).partition("@")
    field = cfg.get("conversation_field", "messages")
    ds = load_dataset(name, split=split, streaming=True)
    return [row[field] for row in itertools.islice(ds, n)]


def load_train_test_examples(cfg: dict, train_n: int, test_n: int) -> tuple[list, list, str, str]:
    """Tiny train + test conversation lists. Prefer Hub test split; else holdout from stream."""
    from datasets import load_dataset

    ref = _dataset_ref(cfg)
    name, _, split = ref.partition("@")
    train_split = split or "train"
    field = cfg.get("conversation_field", "messages")

    train_ds = load_dataset(name, split=train_split, streaming=True)
    train_rows = [row[field] for row in itertools.islice(train_ds, train_n)]

    test_split = _guess_test_split(train_split)
    test_source = test_split or f"{train_split}+holdout"
    if test_split:
        try:
            test_rows = stream_split_examples(cfg, test_split, test_n)
            return train_rows, test_rows, train_split, test_source
        except Exception as exc:  # noqa: BLE001 — Hub split may be missing
            print(f"warn: test split {test_split!r} unavailable ({exc}); using train holdout")
            test_source = f"{train_split}+holdout"

    # Holdout: skip train_n, take next test_n from the same train split.
    hold = load_dataset(name, split=train_split, streaming=True)
    test_rows = [
        row[field]
        for row in itertools.islice(hold, train_n, train_n + test_n)
    ]
    return train_rows, test_rows, train_split, test_source


def encode(tok, messages, marker: str, end_marker: str, max_length: int):
    """Tokenize with the chat template; labels only on assistant spans (marker .. end_marker)."""
    if tok.chat_template is None:
        sys.exit(
            "tokenizer.chat_template is not set. For Ministral-3-Base set chat_template in the "
            "YAML (e.g. posttrain/tracks/mistral/configs/templates/ministral3-ultrachat.jinja)."
        )
    text = tok.apply_chat_template(messages, tokenize=False)
    spans, pos = [], 0
    while (i := text.find(marker, pos)) != -1:
        start = i + len(marker)
        j = text.find(end_marker, start)
        end = len(text) if j == -1 else j + len(end_marker)
        spans.append((start, end))
        pos = end
    enc = tok(
        text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )
    labels = [
        tid if any(s <= off[0] < e for s, e in spans) else -100
        for tid, off in zip(enc["input_ids"], enc["offset_mapping"])
    ]
    return enc["input_ids"], labels, text


def mean_nll(model, tok, examples: list, marker: str, end_marker: str, max_length: int) -> float | None:
    """Mean assistant-token loss on a tiny slice. None when no row has a supervised span."""
    import torch

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total, n = 0.0, 0
    with torch.no_grad():
        for messages in examples:
            ids, labels, _ = encode(tok, messages, marker, end_marker, max_length)
            if not ids or all(label == -100 for label in labels):
                continue
            x = torch.tensor([ids], device=device)
            y = torch.tensor([labels], device=device)
            total += float(model(input_ids=x, labels=y).loss)
            n += 1
    if was_training:
        model.train()
    return None if n == 0 else total / n


def open_local_trackio(
    run_name: str,
    config: dict,
    directory: Path = TRACKIO_LOCAL_DIR,
    *,
    trackio_run: str = "unique",
):
    """Local SQLite only. space_id stays unset so this does not create a Hugging Face Space."""
    from posttrain.launch import TRACKIO_RUN_MODES, replace_trackio_runs

    if trackio_run not in TRACKIO_RUN_MODES:
        sys.exit(f"--trackio-run must be one of {', '.join(TRACKIO_RUN_MODES)}")
    os.environ["TRACKIO_DIR"] = str(directory)
    os.environ.pop("TRACKIO_SPACE_ID", None)
    os.environ.pop("TRACKIO_SERVER_URL", None)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        import trackio
    except ImportError:
        sys.exit("trackio is not installed; uv sync --group local")
    if trackio_run == "stable":
        replace_trackio_runs(TRACKIO_PROJECT, [run_name], trackio_dir=directory)
    trackio.init(
        project=TRACKIO_PROJECT,
        name=run_name,
        space_id=None,
        config=config,
        resume="never",
        embed=False,
        auto_log_gpu=False,
        auto_log_cpu=False,
    )
    return trackio


def check_split(tok, examples: list, name: str, marker: str, end_marker: str) -> None:
    if not examples:
        sys.exit(f"FAIL: {name} split loaded 0 examples")
    ids, labels, _text = encode(tok, examples[0], marker, end_marker, 4096)
    n_lab = sum(l != -100 for l in labels)
    print(
        f"{name}: n={len(examples)} examples; first sample {len(ids)} tokens, "
        f"{n_lab} supervised ({(n_lab / len(ids)) if ids else 0:.0%})"
    )
    if n_lab == 0:
        sys.exit(
            f"FAIL: {name} — marker {marker!r} never matched before {end_marker!r}; "
            "Halo loss masking would find nothing either"
        )
    supervised = tok.decode([t for t, l in zip(ids, labels) if l != -100])
    print(f"--- {name} supervised text (first example, truncated) ---")
    print(supervised[:300])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--track", default=None, help="track under posttrain/tracks/")
    ap.add_argument("--config", default="sft_path_check_minicpm.yaml")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--train-n", type=int, default=4, help="tiny train slice size")
    ap.add_argument("--test-n", type=int, default=2, help="tiny test / holdout slice size")
    ap.add_argument("--load-4bit", action="store_true", help="bitsandbytes NF4 (fits 4 GB)")
    ap.add_argument("--template-only", action="store_true", help="no model; check datasets+masking and exit")
    ap.add_argument(
        "--end-marker",
        default=None,
        help=f"end of assistant span (default: </s> for [/INST], else {END_MARKER_DEFAULT!r})",
    )
    ap.add_argument("--output-dir", default=None, help="save LoRA adapter here (optional)")
    ap.add_argument(
        "--no-trackio",
        action="store_true",
        help="do not write trackio-halo (project halo-competition-local)",
    )
    ap.add_argument(
        "--trackio-run",
        default="unique",
        choices=("stable", "unique"),
        help="unique (default) keeps history. stable replaces the config name.",
    )
    args = ap.parse_args()

    cfg, cfg_path = load_cfg(args.config, args.track)
    marker = cfg.get("assistant_message_template")
    if not marker:
        sys.exit("config has no assistant_message_template; masking would be undefined")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    apply_yaml_chat_template(tok, cfg)
    end_marker = resolve_end_marker(args.end_marker, marker, tok)

    train_n = max(args.train_n, args.steps * args.grad_accum if not args.template_only else args.train_n)
    train_ex, test_ex, train_split, test_source = load_train_test_examples(cfg, train_n, args.test_n)
    print(
        f"dataset: {_dataset_ref(cfg)!r}  train_split={train_split!r}  "
        f"test_source={test_source!r}  marker={marker!r}  end_marker={end_marker!r}"
    )
    check_split(tok, train_ex, "train", marker, end_marker)
    check_split(tok, test_ex, "test", marker, end_marker)

    if args.template_only:
        print("template-only OK (local stand-in; does not prove Halo accepts the YAML)")
        return 0

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        sys.exit("no CUDA device; use --template-only on CPU")
    kw: dict = {"dtype": torch.bfloat16}
    if args.load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], device_map={"": 0}, **kw)
    model.config.use_cache = False
    if args.load_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.get("lora_r", 16),
            lora_alpha=cfg.get("lora_alpha", 32),
            target_modules=cfg["lora_target_modules"],
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    lr = float(cfg.get("learning_rate", 1e-4))
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    run_name = trackio_run_name(cfg_path.stem, mode=args.trackio_run)
    tracker = None
    if not args.no_trackio:
        sidecar = load_sidecar_meta(cfg_path)
        tracker = open_local_trackio(
            run_name,
            {
                "config": cfg_path.name,
                "model": cfg.get("model_name_or_path"),
                "dataset": _dataset_ref(cfg),
                "steps": args.steps,
                "max_length": args.max_length,
                "grad_accum": args.grad_accum,
                "batch_size": 1,
                "n_train": len(train_ex),
                "n_eval": len(test_ex),
                "lr": lr,
                "lora_r": cfg.get("lora_r", 16),
                "load_4bit": args.load_4bit,
                "trackio_run": args.trackio_run,
                "domain": sidecar.get("domain"),
                "student": sidecar.get("student_id"),
                "mode": "sft",
                "arm": "train",
                "source": "local-smoke",
            },
            trackio_run=args.trackio_run,
        )
        print(f"trackio: {TRACKIO_LOCAL_DIR}  project={TRACKIO_PROJECT}  run={run_name}")

    base_eval = mean_nll(model, tok, test_ex, marker, end_marker, args.max_length)
    if base_eval is not None:
        print(f"test loss before: {base_eval:.4f}  (n={len(test_ex)})")
        if tracker is not None:
            eval_payload = trackio_metrics.enrich_eval_logs({"eval_loss": base_eval})
            tracker.log({**eval_payload, "eval/loss": base_eval, "train/global_step": 0}, step=0)

    step_losses = []
    tokens_seen = 0
    t_prev = time.perf_counter()
    it = iter(train_ex)
    try:
        for step in range(1, args.steps + 1):
            total = 0.0
            step_tokens = 0
            for _ in range(args.grad_accum):
                ids, labels, _ = encode(tok, next(it), marker, end_marker, args.max_length)
                if all(l == -100 for l in labels):  # truncated before any assistant token
                    continue
                step_tokens += sum(lab != -100 for lab in labels)
                x = torch.tensor([ids], device="cuda")
                y = torch.tensor([labels], device="cuda")
                loss = model(input_ids=x, labels=y).loss / args.grad_accum
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step_losses.append(total)
            tokens_seen += step_tokens
            now = time.perf_counter()
            step_seconds = max(now - t_prev, 0.0)
            t_prev = now
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"step {step:3d} loss {total:.4f}  peak_mem {peak:.2f} GiB")
            if tracker is not None:
                payload = trackio_metrics.enrich_train_logs(
                    {"loss": total, "learning_rate": lr},
                    tokens_per_step=step_tokens,
                    tokens_seen=tokens_seen,
                    step_seconds=step_seconds,
                    peak_mem_gb=peak,
                )
                payload.update({
                    "train/global_step": step,
                    "train/loss": total,
                    "train/learning_rate": lr,
                    "train/step_time_seconds": step_seconds,
                    "train/peak_allocated_gb": peak,
                })
                if "tokens_per_second" in payload:
                    payload["train/step_tokens_per_second"] = payload["tokens_per_second"]
                tracker.log(payload, step=step)
        tuned_eval = mean_nll(model, tok, test_ex, marker, end_marker, args.max_length)
        if tracker is not None and tuned_eval is not None:
            eval_payload = trackio_metrics.enrich_eval_logs({"eval_loss": tuned_eval})
            if base_eval is not None:
                eval_payload["eval_heldout_delta"] = float(tuned_eval) - float(base_eval)
            eval_payload.update({"eval/loss": tuned_eval, "train/global_step": args.steps})
            tracker.log(eval_payload, step=args.steps)
    finally:
        if tracker is not None:
            tracker.finish()
    if tuned_eval is not None:
        delta = "" if base_eval is None else f"  ({tuned_eval - base_eval:+.4f})"
        print(f"test loss after:  {tuned_eval:.4f}{delta}")

    print(
        f"done. trainable tensors: {len(params)}; "
        f"first/last loss {step_losses[0]:.3f} -> {step_losses[-1]:.3f}"
    )
    if not args.no_trackio:
        print(
            "trackio show: "
            f"TRACKIO_DIR={TRACKIO_LOCAL_DIR} uv run --group local trackio show --project {TRACKIO_PROJECT}"
        )
    print("NOTE: a 10-step loss move is not evidence of learning (single noisy batches).")
    print("NOTE: local LoRA ≠ Halo acceptance — still run Modal ::dry_run then short ::launch.")
    if args.output_dir:
        model.save_pretrained(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
