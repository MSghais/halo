# small_train — test dataset mixes on a small model before the big run

Train a **0.4–1.7B** student with **LoRA, QLoRA or full fine-tuning** on Modal's cheap
GPUs (L4 / L40S), per catalog **domain** or per **source**. Every run measures the base
model and the tuned model the same way, so you can see what each dataset changed before
spending H100 time on a Halo run with Ministral.

**Not Halo.** This runs plain transformers + PEFT. It does not show that Halo accepts a
YAML (use [`../modal/halo_app.py`](../modal/halo_app.py) `::parse_config` for that), and
no number here is a submission claim.

| File | Role |
| --- | --- |
| [`data.py`](data.py) | catalog → chat `messages` rows (messages / chat / alpaca / prompt+response); CPU `list` / `preview` / `tasks` / `overlap` |
| [`students.yaml`](students.yaml) | small students (default `qwen2.5-0.5b`) + `ministral3-3b-base` for a final check |
| [`train_core.py`](train_core.py) | one cell: base eval → train → tuned eval |
| [`modal_app.py`](modal_app.py) | Modal entrypoints `::train`, `::sweep`, `::logs`, `::baseline`, `::report` |
| [`local_run.py`](local_run.py) | same cells on this machine's GPU: `train`, `sweep`, `logs`, `report` |
| [`cells.py`](cells.py) | cell config, run ids, result tables (shared by both runners) |
| `results/` | gitignored tables written by `::sweep` / `::report` |

## What one run measures

You can train one local model on several domains with a single command from the checkout root:

```bash
bash posttrain/local-commands.sh train \
  --domains-multiple finance,customer_support \
  --student qwen2.5-0.5b --mode qlora --steps 10 \
  --train-limit 200 --heldout-limit 40 --max-length 384 \
  --report-to none --tag finance-support
```

The command resolves and deduplicates the domains' train sources, converts their rows,
and saves `train.jsonl`, `eval.jsonl`, and `manifest.json` under the run's `data/` directory.
Bounded row budgets are shared equally between unique sources, with remainders assigned
in selection order. These are example counts, not token weights or equal domain weights.
Both splits must retain at least one example from every selected source. A source load
failure stops preparation; a source with no supervised tokens stops training.

To prepare without a GPU, add `--prepare-only --dataset-output /tmp/finance-support`.
Then use `train --dataset-dir /tmp/finance-support` with the same model options to train
on that saved split. File hashes are checked on reload. Row limits do not change a saved
split; `--seed` still sets the training seed. Build into a new directory to change the split.
The files stay local and are not uploaded to the Hub.

The held-out loss is measured for the mixture and each source before and after training.
Use `--eval-tasks` to select task benchmarks; the wrapper skips them by default.
Repeated normalized input turns are removed across both splits, with eval taking priority,
so actual counts can be smaller than requested. Document, template and paraphrase overlap
remain unchecked by this split procedure. This is a local data experiment; confirm useful
changes through Halo and an independent task evaluation. Long finance prompts may lose
all supervised tokens at 384 tokens; use shorter examples or a longer context on a larger GPU.

| Signal | Source | Answers |
| --- | --- | --- |
| `eval_loss` base → tuned | held-out rows streamed from the **same** sources (assistant tokens only) | Did the model learn this data? Is it already easy for the model (small drop) or noisy (no drop)? |
| lm-eval tasks base → tuned | the domain's catalog `eval_benchmarks` mapped via [`../hub/benchmarks.yaml`](../hub/benchmarks.yaml), `--eval-limit` examples per task | Did it help the benchmark we care about? |
| `--extra-tasks` | any lm-eval tasks, e.g. `arc_easy,hellaswag` | Did it break something else (forgetting)? |
| `overlap` in `result.json` | train + held-out rows against every eval split the domain's `eval_benchmarks` name (any role), via [`../datasets/contamination.py`](../datasets/contamination.py) | Does the mix hold benchmark items, whole (`exact`) or reworded (`near`: at least 10% of the item's 13-token windows)? |

Every run scores the base and the tuned model, locally (`local_run.py`) and on Modal. Base
lm-eval scores are cached per task under `runs/baselines/<student>/<key>/<task>.json`
(the `halo-small-train` volume on Modal, `small_train/runs/` locally). The key covers the
student's model, revision and chat template, `--eval-limit`, `--eval-batch-size`, the seed,
the lm-eval version, the scoring code and `hub/tasks/`; a run evaluates only the tasks
missing there, and a task that fails to load is not cached. A sweep evaluates each
student's base model once, before its cells. A cell given only `--sources` scores its
sources' domain benchmarks. The base held-out loss is measured in every run (step 0),
since it depends on the rows the run draws.

The held-out rows come from each source's train split, not from a benchmark's test split.
A domain benchmark with no lm-eval task is logged as skipped, and one whose eval split
fails to load is listed under `overlap.benchmarks` with its error. The check reports and
does not drop rows; `data.py overlap --domain <d> -n 5000` runs it alone and exits 1 on
any overlap. Hendrycks MATH train holds reworded MATH-500 items, and GSM8K train holds
templates of GSM8K test items.

Unlike Halo, sources marked `include_in_halo: false` are trained on as long as a row
converter exists (MetaMath, GSM8K-train, Hendrycks, Alpaca, Nemotron finance …). That way
you learn whether a source is worth converting **before** converting it. Eval benchmarks
(`train_policy: never`) are never loaded as train rows.

## Training loop = plain Hugging Face

`train_core.py` uses the standard stack: `transformers.Trainer` + `TrainingArguments`,
`DataCollatorForSeq2Seq`, `peft` (`LoraConfig`, `prepare_model_for_kbit_training`),
`bitsandbytes` NF4, and `lm_eval.simple_evaluate`. The only custom piece is the
tokenisation that masks the loss to assistant tokens (works with any chat template).

What the Trainer records, and where to see it:

| What | When | Where |
| --- | --- | --- |
| `loss`, `perplexity`, `learning_rate`, `grad_norm`, `epoch` | every `--logging-steps` (default ≈ 50 points per run) | `modal run` stdout (loss-focused), TensorBoard, Trackio, `trainer_log.jsonl` |
| `tokens_per_step`, `tokens_seen`, `step_seconds`, `tokens_per_second`, `peak_mem_gb` | same logging steps | TensorBoard, Trackio |
| `dataset_tokens`, `dataset_supervised_tokens` | once at first log | Trackio / TensorBoard |
| `eval_<set>_loss` + `eval_<set>_perplexity` (`heldout` + each source) | step 0 (base model), every `total_steps / --eval-points`, end | same |
| lm-eval + loss/perplexity/delta bars | before / after training | `result.json`, `::report`, Trackio `score/...` on `<run>_base` / `<run>_tuned` |

```bash
# step table for one run (any unique substring of the run id)
uv run modal run small_train/modal_app.py::logs --run-id qwen2.5-0.5b_math_lora

# TensorBoard
modal volume get halo-small-train <run_id>/tb ./tb && tensorboard --logdir ./tb

# Trackio (local SQLite on the hf-cache volume; no Space, no Hub sync)
bash posttrain/scripts/pull_trackio_modal.sh --small-train
bash posttrain/scripts/pull_trackio_modal.sh --small-train --show
# Halo experiments (insurance full, etc.) default without --small-train:
#   → posttrain/trackio-halo/ft-mistral.db  project ft-mistral
```

Existing Modal small-train runs live in `hf-cache/trackio/halo-small-train.db`.
Newer cells write `halo-small-train-modal` once that project has logged —
`--small-train --project halo-small-train-modal` then.

Group by `domain` in the Trackio sidebar includes the training run (loss / perplexity /
tokens / held-out curves) and the `_base` / `_tuned` score arms (`score/loss/...`,
`score/perplexity/...`, tuned-only `score/delta/loss/...`). Default `--trackio-run stable`
overwrites the same sidebar name on redo; `--trackio-run unique` keeps stamped history.
Local GPU runs use the same keys under `small_train/runs/trackio`.

How to read it: a source whose `eval_<source>_loss` falls steadily is being learned; a
flat curve means the model already knows it (or it is noise); a rising curve on another
source in the same mix is interference. Training `loss` dropping while every held-out
curve stays flat means memorisation: lower `--epochs` or raise `--n-train`.

## Data loading (cache first, bounded downloads)

Each source is read in this order (`--data-mode auto`, the default):

1. **Local Hugging Face cache.** If the source's data files are already in
   `~/.cache/huggingface/hub` (any earlier download), they are streamed from disk with a
   seeded shuffle. No network, no Arrow copy, no extra disk.
2. **Saved slice.** Rows streamed from the Hub earlier with the same settings are saved
   as JSONL under `$HF_HOME/small_train_slices/` and reused instantly (`--refresh-data`
   ignores them). On Modal this sits on the `hf-cache` volume.
3. **Hub stream.** Only reads what the run needs: at most `5 × rows + 100` rows, a
   shuffle buffer of `min(--shuffle-buffer, 4 × rows)` (`0` = first rows, least data),
   and `--stream-timeout` seconds per source (default 120; the rows read so far are kept).

`--data-mode stream` skips step 1. `--data-mode download` fetches up to `--max-shards`
data files per source (default 1) into the HF cache first, after checking that at least
`--min-free-gb` (2) stays free. Do not call `load_dataset(...)` without `streaming=True`
to "warm the cache": it downloads every file and writes a second Arrow copy (OpenR1:
2.1 GB of Parquet became 4.7 GB of Arrow), and `local_files_only=True` did not stop a
full ultrachat download in testing.

```bash
uv run python small_train/data.py cache --domain math        # what is already local
uv run --group local python small_train/data.py download --sources instruct_tulu3 --max-shards 1
```

## Local GPU (no Modal)

`local_run.py` runs the same `train_core.run()` on this machine, one cell after another,
with tqdm bars plus one line per step / held-out eval. Results go to `small_train/runs/`
(gitignored), base-model lm-eval scores are cached there.

```bash
uv sync --group local --group local-gpu --group small-train     # once
R="uv run --group local --group local-gpu --group small-train python small_train/local_run.py"

$R train --domain math --mode qlora --student smollm2-360m --n-train 40 --max-steps 4 --eval-limit 5   # smoke
$R train --domain math --mode qlora --student smollm2-360m --n-train 400 --eval-limit 20
$R sweep --domains math --modes lora,qlora --per-source --n-train 400 --tag local-a
$R logs <run id substring>
$R report --tag local-a
tensorboard --logdir small_train/runs/<run_id>/tb
# local Trackio (default --report-to tensorboard,trackio). Project halo-small-train.
# Default --trackio-run stable overwrites; unique stamps. Group by domain covers train + score arms.
TRACKIO_DIR=small_train/runs/trackio uv run --group local trackio show --project halo-small-train
```

Sized for a 4 GB RTX 3050: `smollm2-360m` (LoRA, QLoRA, full) and `qwen2.5-0.5b` with
QLoRA. Local defaults are batch 2 × accumulation 8, lm-eval limit 50, and full FT in bf16
with 8-bit AdamW (`--full-fp32` needs ~16 bytes/param). Out of memory: `--max-length 512`,
`--batch-size 1`, `--eval-batch-size 4`. The first lm-eval of a student is slow
(GSM8K is generation: ~4 min for 5 questions on the 3050); later runs reuse the cache.

`minicpm5-1b` fits the 3050 only with QLoRA, `--max-length 384`, `--batch-size 1` and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: its 130k vocabulary keeps the
embedding and head in bf16 (~0.8 GB) and makes each fp32 logits copy ~256 MiB at 512
tokens, which ran out of memory in the backward.

## Modes

| `--mode` | Weights | Default LR | Default GPU | Notes |
| --- | --- | --- | --- | --- |
| `lora` | bf16 base + LoRA (`r=16`, all linear layers) | 2e-4 | L4 | closest to the Halo path configs |
| `qlora` | NF4 4-bit base + LoRA, paged 8-bit AdamW | 2e-4 | L4 | adapter merged into a fresh **bf16** base only for lm-eval or `--save-model`; a loss-only cell frees the 4-bit weights instead of loading that second copy |
| `full` | every weight, fp32 master + bf16 autocast | 2e-5 | L40S | ~16 bytes/param: 0.5B fits L4, 1.7B wants `--gpu L40S` or `A100` |

`eval_loss.base` for `qlora` is measured on the 4-bit base (`base_precision: nf4`).

## Quick start

From `halo-competition/` (Modal set up once — see [`../modal/README.md`](../modal/README.md) §1):

```bash
# 0) CPU: what will be trained and evaluated?
uv run python small_train/data.py list                      # domains: trainable sources / eval tasks
uv run python small_train/data.py list --domain math        # every math entry (+ inventories)
uv run --group local python small_train/data.py preview --domain finance -n 2
uv run python small_train/data.py tasks --domain code

# 1) one cell — math mix, LoRA, default student
uv run modal run small_train/modal_app.py::train --domain math --mode lora

# 2) one source alone, loss only (fastest signal, no lm-eval)
uv run modal run small_train/modal_app.py::train --sources math_metamath --mode qlora --skip-lm-eval

# 3) compare LoRA / QLoRA / full on every trainable domain, plus each source alone
uv run modal run small_train/modal_app.py::sweep \
    --domains general,math,code,finance --modes lora,qlora,full --per-source \
    --extra-tasks arc_easy --tag dec02-a

# 4) A/B explicit source sets on math's eval tasks
uv run modal run small_train/modal_app.py::sweep --domains math \
    --source-sets "math_openr1;math_metamath;math_openr1,math_metamath" --tag math-ab

# 5) tables (markdown + csv + json in small_train/results/)
uv run modal run small_train/modal_app.py::report --tag dec02-a
```

## Useful flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--domain` / `--sources` | — | catalog domain mix, or comma-separated entry ids (`catalog.yaml` or `datasets/candidates/*.yaml`) |
| `--student` / `--students` | `qwen2.5-0.5b` | key in `students.yaml` |
| `--n-train` / `--n-eval` | 2000 / 200 | rows in total, split equally across sources |
| `--max-steps` | 0 (= `--epochs` 1) | cap steps; effective batch = `--batch-size` × `--grad-accum` (4×4) |
| `--max-length` | 1024 | rows whose answer starts past this are dropped (`truncated_before_answer`) |
| `--tasks` / `--extra-tasks` | domain evals / none | lm-eval task override / forgetting guard |
| `--eval-limit` | 100 | examples per lm-eval task (`0` = full task; slow) |
| `--skip-lm-eval` | off | loss only |
| `--halo-only` | off | only `include_in_halo: true` sources (what Halo would train on today) |
| `--gpu` | per mode | `L4`, `A10G`, `L40S`, `A100`, `H100` … |
| `--eval-points` | 5 | held-out evals during training (plus step 0 and the end) |
| `--logging-steps` | 0 (auto ≈ total/50) | Trainer `logging_steps` |
| `--lr` / `--lr-scheduler` / `--warmup-ratio` | per mode / `cosine` / 0.03 | optimiser schedule |
| `--report-to` | `tensorboard,trackio` | Trainer `report_to` (`none` to turn off) |
| `--trackio-run` | `stable` | `stable` overwrites the same Trackio name; `unique` stamps a new run |
| `--data-mode` | `auto` | `auto` / `stream` / `download` (see Data loading) |
| `--shuffle-buffer` / `--stream-timeout` | 5000 / 120 | Hub stream limits (buffer is also capped at 4 × rows) |
| `--max-shards` / `--refresh-data` | 1 / off | download-mode files per source / ignore saved slices |
| `--save-model` | off | `::train` only: save merged bf16 weights to `/runs/<run_id>/model` |

## Reading results

- **Benchmarks:** each task keeps every score base → tuned (`lm_eval.tasks.<task>.metrics`
  in `result.json`, `score/<task>/<metric>` bars in Trackio); `*` in the table marks the
  headline from [`../hub/benchmarks.yaml`](../hub/benchmarks.yaml). GSM8K `strict-match`
  needs the `####` answer line, so read it beside `flexible-extract`.

- **Noise:** with `--eval-limit 100`, one example is 1 point, and the standard error is
  about ±4–5 points near 50% accuracy. Treat lm-eval deltas under ~3 points as noise; use
  `--eval-limit 0` or a second `--seed` before trusting a ranking. `eval_loss` on 200
  held-out rows is much steadier, which makes it the main signal for ranking *sources*.
- **Compare like with like:** same student, mode, `--n-train` and seed. A source that
  wins on a 0.5B model is a candidate, not a guarantee, for Ministral-3-3B; confirm the
  winning mix once with `--student ministral3-3b-base` (untested here: the `mistral3`
  wrapper may not load with `AutoModelForCausalLM`), then go to Halo.
- **Code evals** (`humaneval`, `mbpp`, …) run model-written code inside the Modal
  container, as [`../modal/release_app.py`](../modal/release_app.py) does.
- Each `result.json` has `data.per_source` (rows streamed, unconvertible, kept) and
  `data.train` counts (`template_mismatch`, `truncated_before_answer`,
  `masked_last_turn_only`). Check these first when a source looks bad.

Inspect raw results:

```bash
modal volume ls halo-small-train
modal volume get halo-small-train <run_id>/result.json ./result.json
```

## Then: big run

1. Pick the winning domain mix / sources from `results/<tag>.md`.
2. Convert any non-Halo-ready winner (`datasets/convert.py`) and `validate.py` it.
3. `scripts/compose_config.py compose --method sft --domain <d> --student ministral3-3b-base`.
4. `modal/halo_app.py::parse_config` → `::dry_run` → `::launch` (see [`../COMMANDS.md`](../COMMANDS.md)).
