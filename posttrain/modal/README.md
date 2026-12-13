# Modal CLI — Halo post-training (workshop)

Run Halo `sft` / `teacher-distill` (and later methods) on cloud GPUs from this repo.
Halo stays inside White Circle’s ECR image; [`halo_app.py`](halo_app.py) only wraps
`halo launch`.

| Doc | Role |
| --- | --- |
| **This file** | Modal command line for post-training |
| [`../COMMANDS.md`](../COMMANDS.md) | Catalog + **preflight ladder** (local option 2 → Modal) |
| [`../scripts/local_sft.py`](../scripts/local_sft.py) | Laptop template + train/test dataset check / 4-bit LoRA (**not** Halo) |
| [`../tracks/mistral/POSTTRAINING.md`](../tracks/mistral/POSTTRAINING.md) | Estimand, freeze, path vs recipe |
| [`../datasets/README.md`](../datasets/README.md) | Domain train/eval mixes |

Does **not** import `labs/runners/modal` or `slm-tune`. A Modal run here is not H0 evidence.
Run local `local_sft.py --template-only` (and optional `--load-4bit` on MiniCPM) **before**
`::launch` when iterating YAMLs — see [`../COMMANDS.md`](../COMMANDS.md) § Preflight ladder.

```text
Laptop                         Modal (track.yaml gpu)          Volume
------                         ----------------------          ------
modal run …::launch ──────►  Halo ECR image (track.yaml halo_image), cwd /workspace
                              halo launch <method> posttrain/tracks/<track>/configs/<yaml>
                              /workspace/posttrain/  ◄── mounted posttrain/
                              /runs/<id>/      ──────────────►  halo-competition-runs
                              HF cache         ──────────────►  hf-cache
```

---

## Matched before/after experiments

For insurance SFT, choose a budget from
[`insurance.yaml`](../tracks/mistral/presets/insurance.yaml):

```bash
# From the repository root, preview without starting a GPU:
bash posttrain/modal-commands.sh experiment --domain insurance --preset smoke --dry-run

# Same budget words on the laptop (numeric caps only; tasks stay --eval-tasks):
bash posttrain/local-commands.sh experiment --domain insurance --preset smoke --dry-run

# Run baseline, training and evaluation, then upload the model privately:
bash posttrain/modal-commands.sh experiment --domain insurance --preset smoke

# Train for one epoch on up to 100 rows and compare base and trained scores:
bash posttrain/modal-commands.sh experiment --domain insurance --preset full --mode qlora

# Evaluate the complete insurance suite on both models:
bash posttrain/modal-commands.sh experiment --domain insurance --preset full \
  --eval-spec tracks/mistral/evals/insurance.yaml

# Two-stage SFT then DPO (needs datasets/out/synth/insurance/dpo.jsonl):
bash posttrain/modal-commands.sh experiment --domain insurance --preset sft-dpo

# Override a preset's train caps and steps (eval suite stays the preset's):
bash posttrain/modal-commands.sh experiment --domain insurance --preset pilot \
  --train-limit 1000 --heldout-limit 100 --steps 100
```

| Preset | Kind | Training row cap | Held-out loss row cap | Eval suite | Training steps |
| --- | --- | --- | --- | --- | --- |
| `smoke` | budget | 16 | all | 5 rows per task | 10 |
| `pilot` | budget | all | all | compare (per-task caps) | 20 |
| `full` | budget | 100 | 32 | 50 rows per task | one epoch (`--steps 0`) |
| `sft-dpo` | stack | all | all | compare | recipe budget per stage (SFT → DPO) |

Mistral and Nemotron's business-domain `full` budgets use a capped training
subset and the recipe's one-epoch schedule. The evaluation suite caps the same
tasks for the base and trained models.

Qwen4 cyber stacks live in [`tracks/qwen/presets/cyber.yaml`](../tracks/qwen/presets/cyber.yaml)
(`sft-kto`, `sft-grpo`). Inkling cyber has the same `sft-grpo` stack in
[`tracks/inkling/presets/cyber.yaml`](../tracks/inkling/presets/cyber.yaml), student
`inkling2-mini`, LoRA on the text-tower attention. Smoke uses a 5-row suite; pilot and the
stacks use [`cyber-compare.yaml`](../tracks/qwen/evals/cyber-compare.yaml) (cheap generation
on `cti_rcm`, 200-row caps on the large MCQs). Publish with `--preset full` or
`--eval-spec tracks/qwen/evals/cyber-heldout.yaml`.
Stage 2 reads `datasets/out/synth/cyber/kto.jsonl` or `grpo_offline.jsonl`, written by
`python -m posttrain.synth.export --domain cyber` from the `cyber_*` sidecars. Phase 1 is
single-stage SFT (Heimdall plus `--synth-data-used train`). An API teacher writes those synth
answers through `posttrain/synth`; record its model id and licence on the dataset card before
a full generation. The Nebius registry default is `deepseek-ai/DeepSeek-V3`.

```bash
# Phase 1 — Qwen4 SFT on cyber (Heimdall + synth train mix), compare eval:
bash posttrain/modal-commands.sh experiment \
  --track qwen --student qwen4-35b-a3b \
  --domain cyber --method sft --adapter lora --data catalog \
  --synth-data-used train \
  --preset pilot

# Phase 2 smoke — about 10 steps per method on B200 before a stack:
bash posttrain/modal-commands.sh train \
  --track qwen --student qwen4-35b-a3b --domain cyber \
  --method kto --data synth --steps 10 --no-hf-push
bash posttrain/modal-commands.sh train \
  --track qwen --student qwen4-35b-a3b --domain cyber \
  --method grpo/offline --data synth --steps 10 --no-hf-push

# Full stacks after smokes pass (compare suite; override for the publishable set):
bash posttrain/modal-commands.sh experiment \
  --track qwen --student qwen4-35b-a3b --domain cyber \
  --preset sft-kto
bash posttrain/modal-commands.sh experiment \
  --track qwen --student qwen4-35b-a3b --domain cyber \
  --preset sft-kto --eval-spec tracks/qwen/evals/cyber-heldout.yaml
```

`--adapter` and `--mode` are the same flag (default `lora`); Modal writes `--adapter` into the
composed recipe and the Hub repo name (`<student>-<domain>-<method>-<adapter>`).
Budget presets append `-smoke`, `-pilot` or `-full`, as in `qwen4-35b-a3b-cyber-sft-lora-pilot`.
The experiment tag and `--split-preset` leave the name unchanged. A stack scores the pinned base, the
first-stage checkpoint and the final standalone export on the same eval. It publishes that
final export in one repo whose name and card record both stages. Explicit flags override
preset values in either argument order. Budget presets select the domain eval suite and require
SFT/catalog. Stack presets own methods, data and per-stage steps; they use the compare suite
unless `--eval-spec` overrides. You can edit the YAML to change the budgets. `full` means all
available data; it does not generate data or establish final submission readiness. The selected
eval suite still controls the tasks, seeds and per-task caps unless `--eval-tasks` /
`--eval-limit` override them (one `--eval-limit` replaces every task's cap).

Recipe knobs shared with local (`--lr`, `--lora-r`, `--lora-alpha`, `--max-length`, `--epochs`,
`--seed`) patch the composed YAML through `scripts/patch_recipe.py`. `train` gets an automatic
`--variant` when the patch changes the recipe (`--tag` can supply the variant instead).
`--epochs` needs `--steps 0`. `--tag` on `experiment` prefixes the experiment id.

Local `local-commands.sh` accepts the same shared words, including `--data synth`, `--eval-spec`,
and the recipe knobs above. Local-only flags (`--sources`, `--jsonl`, …) are refused here with
a pointer to that script.

Row limits cap existing splits. The insurance seed pack has 1,520 train rows. The SFT
recipe holds out one percent for loss (about 16 rows) and the task eval is 456 questions
from held-out documents. Larger limits retain the available rows. Held-out loss rows are
separate from task evaluation questions. The experiment saves the resolved row limits, selected counts
and evaluation settings in its artifacts. Pass `--no-hf-push` to skip model uploads or
`--foreground` to keep the run attached.

From the repository root, use the [Modal command helper](../modal-commands.sh) to select a
student and domain, compose its SFT config and launch the existing apps:

```bash
bash posttrain/modal-commands.sh models --track mistral
bash posttrain/modal-commands.sh domains
bash posttrain/modal-commands.sh train --domain math --student ministral3-8b-instruct --steps 100
bash posttrain/modal-commands.sh experiment --domain math --steps 100
bash posttrain/modal-commands.sh experiment --track qwen --student qwen3.5-9b --domain math --dry-run
```

The helper defaults to Mistral, ten training steps, detached Modal runs and the apps' Trackio
logging. It enables private Hub uploads; `--no-hf-push` skips them. `--dry-run` prints commands without writing configs or calling
Modal. `parse` composes and parses the config on a Modal CPU; `baseline` stops after baseline
scoring. `--steps 0` uses the recipe budget. Model and dataset loading can take longer than training.

Math uses the existing 50-example, one-seed smoke evaluation. Other domains require
`--eval-spec <path>` with a matching domain. Relative paths resolve from your calling directory,
then from `posttrain/`. Pass app options after `--`, such as `--rerun-baseline`, `--report-to-none`
or `--resume <id>`. Resume requires the original model, domain, steps, eval spec and unchanged
source. Run `bash posttrain/modal-commands.sh help` for all options.

The helper does not establish competition readiness or fix the optional judge deployment issue:
the experiment app includes a judged evaluator requiring the `llm-judge` secret, even when the
chosen evaluation does not need a judge. Deployment without that secret remains unverified.

`experiment_app.py` runs a baseline evaluation, trains through the existing Halo launcher,
evaluates the checkpoint, then compares every matched seed. After that comparison it writes
a model card that leads with held-out loss and base-versus-tuned scores, then a Trackio
training curve when logging was on, then training data and hyperparameters. Unless
`HALO_HF_PUSH=0`, it uploads the checkpoint and that card to a private Hub repo named
`<student>-<domain>-<method>-<adapter>[-<budget-preset>]`. Run from
`posttrain/` after the one-time setup below:

```bash
POSTTRAIN_TRACK=mistral uv run --group hub modal run --detach modal/experiment_app.py::run \
  --config sft_math_ministral3_8b_instruct.yaml \
  --eval-spec tracks/mistral/evals/math-smoke.yaml \
  --max-steps 10
```

This example scores 50 GSM8K examples before and after ten training steps. It checks the
pipeline; it is not a competition result. Ten steps do not limit model downloads or dataset
preparation. Keep development examples separate from the final test when tuning recipes.

The training stage logs to Trackio. Its SQLite is `/runs/<run id>/trackio` on
`halo-competition-runs`. The project is the track id, `ft-mistral` for this example, and
the run name is the training run id stored at `results.train.run_id` in the experiment
state. `--no-trackio` leaves logging off. `--report-to-none` also leaves it off, and
that flag wins when both are set. The saved `training-config.yaml` keeps
`report_to: none`. The job launches `config.trackio.yaml`, which also sets
`enable_efficiency_metrics: true` so Halo's EfficiencyCallback writes tokens/s, step
time and peak memory into the same Trackio run. Section 7 shows how to open the
database.

Ministral 3 Hub configs are `mistral3` composites. `AutoModelForCausalLM` rejects that class.
Evaluation loads `Mistral3ForConditionalGeneration` and runs text tasks with no images, which
uses the text tower. A change to this loader changes the experiment source digest, so resume
of an experiment started on the previous code is refused.

The evaluation YAML declares `name`, `domain`, `seeds`, `limit`, `num_fewshot`,
`apply_chat_template` and `batch_size`, plus either `tasks` or `roles`. `domain` is a
`datasets/catalogs/` domain. Without `tasks`, the tasks are the lm-eval names of the
domain's `eval_benchmarks` whose role is in `roles` (default: every role), mapped through
`hub/benchmarks.yaml`; a benchmark with no lm-eval task (MATH-500 today) is printed as
skipped. Explicit `tasks` must hold every primary task of the domain, and a domain whose
primary benchmark maps to no task is refused. For a full evaluation, use `limit: 0` and
three distinct seeds. That alone does not establish submission readiness.

Give `batch_size` as an integer when a task generates (`generate_until`). For
generation, lm-eval's `auto` sizes the batch with a test forward at the model's full
context length. On a long-context model that test runs out of memory even at one row,
and lm-eval then falls back to batch 1 without an error. The track specs pin 16 (MoE
students) or 32 (dense students). Baseline and trained runs must use the same value,
since the baseline cache key includes it.

Before training, the experiment checks the runs volume on CPU for each pinned baseline
task and seed. It verifies the summary, sample counts, fingerprints and file checksums.
A complete hit skips the GPU. A partial hit evaluates only missing tasks and combines
the scores and samples in the requested run. See `cache.sources` and `cache.evaluated`
in the baseline result. Training and trained evaluation still run.

The index lives under `/runs/baselines/<model>/cache/v2/<task-key>/<limit>.json`.
The key covers model and tokenizer revisions, seed, batch size, few-shot and template
settings, image, lm-eval version, judge model for judged tasks, and the task's local
definition, templates, functions and data. Bump the protocol in `posttrain/baselines.py`
when changing shared loading or scoring behavior. For a different limit, lm-eval
can replay matching deterministic text requests and recompute metrics over the requested
examples. A different limit still allocates a GPU. Use `--rerun-baseline` on a new
experiment to refresh results, including after an unpinned upstream dataset changes.

The SFT recipes split `test_size` off the training data and evaluate it with
`eval_on_start: true`, so step 0 is the base model's held-out loss. The training result
records `heldout_loss` (base, last evaluation, its step) from the final checkpoint's
`trainer_state.json`, and `comparison.json` carries it. The last evaluation is the final
step only when `eval_steps` divides the run. A config that evaluates without
`eval_on_start` is refused before training, and one that recorded no held-out loss is
refused at compare.

Each experiment prints its ID and saves `state.json`, `training-config.yaml`,
`evaluation-spec.yaml`, `provenance.json`, per-seed summaries in `baseline/` and `trained/`,
and, on completion, `comparison.json` and `README.md` under
`runs/experiments/<id>/`. The same files are backed up to `halo-competition-runs` at
`/experiments/<id>/`; checkpoints and per-example outputs remain under their training and
evaluation paths on that Volume. The state includes the source commit, dirty flag, workshop
source digest, image tag and pinned base-model revision. Dataset references are preserved
as supplied; the runner does not freeze unpinned dataset revisions automatically.

Use the same arguments with `--resume <id>` after an interruption. Completed stages are reused
and pending Modal call IDs are retrieved instead of launching duplicate training. Input or
workshop-source changes require a new experiment. Modal call outputs have finite retention;
resume promptly. To restore local state on another machine with identical source files:

```bash
modal volume get halo-competition-runs /experiments/<id> runs/experiments/<id>
```

`--stage baseline` stops after baseline scoring. Subsequent invocations with `--resume <id>`
can use `--stage train`, `--stage evaluate`, or `--stage compare`. The default `all` continues
through every unfinished stage. A failed stage remains recorded; add `--retry-failed` to
retry only after Modal confirms the call failed, timed out or terminated. Failed call IDs
remain in the experiment history. This retries a training job from the beginning, not its
optimizer state.

Both evaluations use the pinned base tokenizer and model revision. The comparison rejects
mismatched seeds, tasks, harness versions, settings, counts and example/prompt fingerprints.
It preserves every metric and per-seed score, including negative deltas, and reports means.
It does not prove that the training data are free of benchmark contamination.

The experiment writes that card itself after compare, and uploads it with the checkpoint
when `HALO_HF_PUSH` is on (the helper default). To rebuild a card without uploading:

```bash
modal volume get halo-competition-runs /<training-run-id>/training-config.yaml runs/<training-run-id>/training-config.yaml
uv run --group hub python scripts/build_model_card.py \
  --run-dir runs/<training-run-id> --repo-id <owner>/<model> --status candidate \
  --comparison runs/experiments/<id>/comparison.json
```

The card then reports matched repeat means instead of choosing the newest evaluation.
The workflow still needs a portable, account-independent scorer and the completed competition
manifest before final submission.

## 1. One-time setup

From any machine with the Modal CLI (usually the laptop):

```bash
cd /path/to/halo-private/posttrain

pip install modal
modal setup                          # browser auth

# Hub downloads inside the container (gated models need a token with access)
modal secret create huggingface HF_TOKEN=<your-hf-token>
```

Check the secret exists:

```bash
modal secret list
```

**Image and GPU** come from the track's `track.yaml` (Mistral:
[`../tracks/mistral/track.yaml`](../tracks/mistral/track.yaml), `halo:hopper-1.3.0` on `H100`;
pins in [`../tracks/mistral/TRACK.md`](../tracks/mistral/TRACK.md)). Use a `blackwell-*` tag with a
B200/B300 GPU. The track is `POSTTRAIN_TRACK`, else the only one under `tracks/`.

Prefer Modal Image Builder ≥ `2025.06` (`MODAL_IMAGE_BUILDER_VERSION=2025.06`), or pin
`typing_extensions>=4.14` and `aiohttp>=3.12` on a legacy builder (Halo `human-docs/modal.md`).

Volumes are created on first use: `hf-cache`, `halo-competition-runs`.

---

## 2. Entry points (`halo_app.py`)

All commands from **`posttrain/`** (or prefix `posttrain/` from the repo root). App path:

`modal/halo_app.py`

| Entrypoint | GPU? | What it does |
| --- | --- | --- |
| `::list_methods` | no | `halo launch --list` inside the image |
| `::parse_config` | no | `HaloArgumentParser` on the YAML (unknown keys / YAML 1.1 booleans) |
| `::dry_run` | no | Print the exact `halo launch` argv (**does not** parse the training YAML) |
| `::launch` | **yes** (`track.yaml` `gpu`) | Real post-training; writes `/runs/<run_id>/meta.json` + `run.log` |

Shared flags on `dry_run` / `launch`:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--method` | `sft` | Halo method: `sft`, `teacher-distill`, … |
| `--config` | `path_smoke_gemma4_lora.yaml` | Path under the track's `configs/` (`generated/<stem>.yaml` too), or checkout-relative |
| `--nproc` | `1` | Processes; keep `1` until multi-GPU is verified on Modal |
| `--overrides` | `""` | Extra Halo field overrides (space-separated) |

`::launch` only:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--max-steps` | `10` | Caps the run (`--max_steps=` on Halo). Use `0` to leave YAML epochs alone |
| `--variant` | `""` | Arm suffix (`[a-z0-9.-]`). Required with `--overrides`: the arm becomes `<stem>__<variant>` |
| `--trackio` / `--no-trackio` | on | Launch a copy of the YAML with `report_to: trackio`, `project: <track id>`, `trackio_static_space_id: false`; SQLite under `/runs/<run id>/trackio` |
| `--trackio-run` | `unique` | `stable` overwrites the Halo arm name in Trackio; `unique` uses `arm@UTC`. Artifact dirs stay stamped either way |
| `--report-to-none` | off | Force `--report_to=none`; turns Trackio off. With `--no-trackio` alone the YAML's `report_to` stands (`none` in every committed YAML) |

`::parse_config` checks that Trackio copy with the image's Halo parser (CPU); `--no-trackio` checks the YAML as committed.

---

## 3. Local scripts (no Modal GPU)

Use these before spending credits:

```bash
# Domain / dataset catalog
python datasets/list_catalog.py --domains
python datasets/list_catalog.py --show-halo-dataset general

# Exact argv Modal will run (no Halo install required)
python scripts/launch_halo.py \
  --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10 --dry-run

python scripts/launch_halo.py \
  --method teacher-distill --config distill_path_check.yaml --max-steps 20 --dry-run
```

---

## 4. Modal — discover, parse, dry-run

```bash
# What methods the image knows
modal run modal/halo_app.py::list_methods

# CPU: HaloArgumentParser (catches unknown keys / YAML 1.1 booleans)
modal run modal/halo_app.py::parse_config \
  --method sft \
  --config path_smoke_gemma4_lora.yaml
# Must FAIL — planted max_seq_length:
modal run modal/halo_app.py::parse_config \
  --method sft \
  --config parse_fail_bad_key.yaml

# Resolve config + print halo launch command (argv only; does not parse YAML)
modal run modal/halo_app.py::dry_run \
  --method sft \
  --config path_smoke_gemma4_lora.yaml

modal run modal/halo_app.py::dry_run \
  --method teacher-distill \
  --config distill_path_check.yaml
```

Always `::parse_config` then `::dry_run` a new YAML once before `::launch`.

---

## 5. Modal — post-training (`::launch`)

### 5.1 Plumbing smoke (not a Mistral claim)

Proves Modal + Halo image + Hub download. Uses Gemma 4 E2B (DeepMind track) + UltraChat (`chat_ultrachat`).

```bash
modal run modal/halo_app.py::launch \
  --method sft \
  --config path_smoke_gemma4_lora.yaml \
  --max-steps 10
```

### 5.2 Ministral SFT path check

After [`TRACK.md`](../tracks/mistral/TRACK.md) pins / derivative answer and credits exist:

```bash
modal run modal/halo_app.py::launch \
  --method sft \
  --config sft_path_check.yaml \
  --max-steps 10
```

If the `mistral3` VLM wrapper is refused: extract the text tower once and retry — do **not**
write a custom loader in this repo. Both failures → stop (see track README).

### 5.3 Teacher-distill path check

Stock 3B ← 8B. **Path result only** — do not overwrite the brainstorm’s 1.6–1.9B memory estimate.

```bash
modal run modal/halo_app.py::launch \
  --method teacher-distill \
  --config distill_path_check.yaml \
  --max-steps 20
```

### 5.4 Domain mix (multi-dataset) post-training

1. Get the Halo `dataset:` list from the catalog.
2. Put it in a config under `tracks/<track>/configs/` (copy an existing YAML, keep comments).
3. Dry-run, then launch.

```bash
python datasets/list_catalog.py --show-halo-dataset general
# → dataset list: UltraChat + Tulu-3

# After you add e.g. tracks/mistral/configs/sft_general_mix.yaml with that dataset: list:
modal run modal/halo_app.py::dry_run \
  --method sft --config sft_general_mix.yaml

modal run modal/halo_app.py::launch \
  --method sft --config sft_general_mix.yaml --max-steps 100
```

Math domain (OpenR1 paste-ready today):

```bash
python datasets/list_catalog.py --show-domain math
python datasets/list_catalog.py --show-halo-dataset math
```

Never put catalog `eval_benchmarks` into Halo `dataset:`.

### 5.5 Field overrides

```bash
modal run modal/halo_app.py::launch \
  --method sft \
  --config sft_path_check.yaml \
  --max-steps 10 \
  --overrides "learning_rate=1e-5 per_device_train_batch_size=1"
```

---

## 6. Shipped configs → methods

| Config file | Method | Purpose |
| --- | --- | --- |
| `path_smoke_gemma4_lora.yaml` | `sft` | Modal+Halo plumbing (Gemma 4 E2B) |
| `sft_path_check.yaml` | `sft` | Ministral-3-3B-Base load + short SFT |
| `distill_path_check.yaml` | `teacher-distill` | 3B←8B distill path check |

Configs live in [`../tracks/mistral/configs/`](../tracks/mistral/configs/). The apps mount
`posttrain/` at `/workspace/posttrain` and run `halo launch` from `/workspace`, so a config's
checkout-relative paths resolve as in a local Halo container. Add new YAMLs there; the next
`modal run` picks them up (local dir mount).

---

## 7. Outputs and volumes

| Path in container | Volume / source |
| --- | --- |
| `/workspace/posttrain/` | Local `posttrain/` (no `.venv`, `runs/`, `docs/`, `small_train/`) |
| `/runs/<run_id>/meta.json` | `halo-competition-runs` |
| `/runs/<run_id>/run.log` | `halo-competition-runs` |
| `/runs/<run_id>/output/` | Checkpoint dir (`--output_dir`) |
| `/root/.cache/huggingface` | `hf-cache` |
| `/runs/<run_id>/config.trackio.yaml` | The YAML a Trackio run launched |
| `/runs/<run_id>/trackio/` | That run's Trackio SQLite (`TRACKIO_DIR`) |
| `/runs/trackio/` | Shared Trackio DB (successful training runs and paired evaluations) |

`<run_id>` is `<arm>@<UTC stamp>`. `meta.json` records arm, variant, overrides, method,
config, image tag, cmd, exit code and the Trackio project/run. The default `--trackio-run unique` keeps stamped history.
Use `--trackio-run stable` to replace the arm only after successful training. A failed
job keeps its own logs. Training stdout/stderr is the function's own stdout (foreground
`modal run`, `modal app logs`, Modal Logs tab) and the same bytes in `run.log` on the
volume. The shared writer uses the project key in the Modal Dict
`halo-trackio-writers` from volume reload through commit. If a worker dies with the
key held, confirm no writer is active before removing that project's stale key.

### Benchmark results and local sync

For a compact Trackio view, pull the project from the repository root with
`bash posttrain/scripts/pull_trackio_modal.sh --project ft-hf --graphs`.
Replace `ft-hf` with the desired track. The view pairs benchmark bars with training
curves by training run ID. Hover over points for optimizer steps and values.
A warning marks a saved tuned loss that differs from the last logged evaluation.
Check the checkpoint before using that result. The view never replaces measurements.

This is a snapshot. Repeat the command to refresh it. To view an existing local
copy offline, run `python3 posttrain/scripts/trackio_graphs.py posttrain/trackio-halo/ft-hf.db`
and open the printed file URL. The HTML embeds the selected project's metrics.
Use `--show` for the standard dashboard with all diagnostics.


Filter by `arm=evaluation` for the summary table, inline rate bars and per-seed
scores. Filter by `arm=train` for training curves. Task size counts the whole task.
Individual metrics can cover fewer examples. Delta means tuned minus reference.
Limited runs and single-seed comparisons are previews.

The local launcher refreshes `posttrain/trackio-halo` from Modal after training
and comparison. A detached job can finish after the launcher disconnects. Pull
again to refresh. Modal owns matching run IDs. Local-only runs stay local.
The laptop smoke project stays separate because it uses a different trainer.

Run these from the repository root with the posttrain local dependency group installed.

```bash
bash posttrain/scripts/pull_trackio_modal.sh --project ft-mistral --preview
bash posttrain/scripts/pull_trackio_modal.sh --project ft-mistral --backfill
bash posttrain/scripts/pull_trackio_modal.sh --project ft-mistral --show
```

Preview checks saved experiments without updating either dashboard. Backfill saves
a verified copy under `trackio-backups/<project>/` before updating the private
volume and local mirror. Repeating it skips existing comparisons. Use a fresh
`--dest` if a local schema differs from the cloud copy.

Inspect volume (Modal CLI):

```bash
modal volume ls halo-competition-runs
modal volume get halo-competition-runs <run_id>/meta.json ./meta.json
bash posttrain/scripts/pull_trackio_modal.sh --show
# → posttrain/trackio-halo/ft-mistral.db  (Halo experiments; insurance full, etc.)
# small-train cells: bash posttrain/scripts/pull_trackio_modal.sh --small-train --show
```

### Auto-push to Hugging Face

By default a successful `::launch` uploads the model, config and `meta.json` to a
**private** repo, including short path checks (`HALO_HF_PUSH=0` skips it). The `huggingface` secret needs a token with **write** access.
Set these in the local shell:

| Env var | Default | Effect |
|---------|---------|--------|
| `HALO_HF_PUSH` | `1` | `0` skips the push |
| `HALO_HF_NAMESPACE` | token's user | Owner (user or org) of the repo |
| `HALO_HF_REPO` | Generated from the recipe and budget preset | Overrides the entire repo ID. Later runs with the same ID add commits. Falls back to `halo-<run id>` when student or domain is missing |
| `HALO_HF_PUBLIC` | `0` | `1` creates the repo public |

```bash
HALO_HF_PUSH=0 modal run modal/halo_app.py::launch --method sft --config path_smoke_gemma4_lora.yaml
```

A failed push does not fail the run: see `hf_push` in `meta.json`. That upload is the stub
written at the end of training. A matched experiment leaves training unpushed and uploads
the full card after compare. A launch that never ran an experiment still needs
`release_app.py` for evaluation and `scripts/build_model_card.py` for the card.

### 7.1 Artificial Analysis Intelligence Index evals

Catalog domains `aa_intelligence_v3` and `aa_intelligence_v5` hold the public parts of AA's
v3 and v5.0.2 eval sets. The topic domains reference the matching ones (and their topic
slices) with role `stretch`, which runs only when asked for (`roles: [stretch]`).
Scores use our harness and judge model: never cite them as an AA Index score.

| Kind | Benchmarks | Runs in | Needs |
| --- | --- | --- | --- |
| lm-eval | MMLU-Pro, GPQA Diamond, AIME 2025 | `release_app.py::evaluate` | — |
| LLM-judged lm-eval | HLE, HLE-Diamond, AA-Omniscience (+ topic slices) | `release_app.py::evaluate` | secret `llm-judge` |
| Agentic | Terminal-Bench 4.1, Terminal-Bench-Science 0.1, AutomationBench, AA-Briefcase-Lite, CoworkerBench | `agent_eval_app.py::evaluate` | secret `llm-judge` (Briefcase); secret `openrouter` (CoworkerBench) |

The `llm-judge` secret holds `JUDGE_API_KEY` and either `JUDGE_MODEL` or a
`JUDGE_PROVIDER` with a default model (`providers/providers.yaml`). HLE and HLE-Diamond are
gated: the `huggingface` secret's account must accept their terms. Run these from
`posttrain/` through `uv run` so the host has `ruamel.yaml` (a bare `modal` on the
system Python raises `ModuleNotFoundError: No module named 'ruamel'`).

```bash
modal secret create llm-judge JUDGE_PROVIDER=openai JUDGE_MODEL=<model> JUDGE_API_KEY=<key>
modal secret create openrouter OPENROUTER_API_KEY=<key>
POSTTRAIN_TRACK=mistral uv run modal run modal/release_app.py::evaluate \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --tasks hle_diamond,aa_omniscience --limit 5
POSTTRAIN_TRACK=mistral uv run modal run modal/agent_eval_app.py::evaluate \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --benchmarks terminal_bench --n-tasks 2 --label smoke
POSTTRAIN_TRACK=mistral uv run modal run modal/agent_eval_app.py::evaluate \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --benchmarks coworker_bench --n-tasks 1 --label smoke
```

CoworkerBench defaults to OpenRouter for coworkers and the judge (`CB_MODEL_PROVIDER=openrouter`,
as in the [dataset quickstart](https://huggingface.co/datasets/mercor/coworker-bench)). Create the
`openrouter` Modal secret once; the Harbor worker reads `OPENROUTER_API_KEY` from it, so the smoke
command needs no key on the line. Optional overrides: `OPENROUTER_API_KEY` in `posttrain/.env` or
the shell, or the paper Fireworks route with
`CB_MODEL_PROVIDER=fireworks FIREWORKS_API_KEY=…`.

`agent_eval_app.py` serves the model with Halo's `vllm-0.32.0` image (a run's adapter is
merged first, into `/runs/<id>/merged`) behind an API-keyed Modal tunnel, at temperature 0
and 16,384 output tokens. The vLLM image already has files under
`/root/.cache/huggingface`, so the shared `hf-cache` volume is mounted at `/hf-cache` for
serve (same volume root as training / lm-eval). Terminal-Bench runs through harbor's
mini-swe-agent on Modal Sandboxes, AutomationBench on its simulated apps, and Briefcase
through Stirrup in an offline Sandbox per task with LaTeX, LibreOffice and FFmpeg. Results
land beside lm-eval's under `eval/<label>/results.json`; harness artifacts (harbor jobs,
exports, deliverables, transcripts, verdicts) under `eval/<label>/artifacts/`. `--n-tasks`
> 0 is a smoke the card marks limited. `--vllm-args` appends serve flags; the tool parser
is `mistral`.

---

## 8. GPU / scope

| Shape | Status |
| --- | --- |
| 1× GPU (`track.yaml`), LoRA / path check | Supported ([Halo #223](https://github.com/whitecircle/halo/issues/223)) |
| `nproc` > 1 | Untested here — keep `--nproc 1` |
| Online GRPO / vLLM second container | Out of scope for this app |
| Multi-student × multi-domain compose | Built — `compose_config.py` / [`../COMMANDS.md`](../COMMANDS.md) §4; Modal still one cell per `::launch` |

The GPU on `::launch` and `::evaluate` is the track's `gpu`.

---

## 9. Troubleshooting

| Symptom | What to try |
| --- | --- |
| Secret / 401 on Hub download | `modal secret create huggingface HF_TOKEN=...` with a token that can read the model |
| Config not found | File must live under `tracks/<track>/configs/`; pass its path there (`sft_path_check.yaml`, `generated/<stem>.yaml`) |
| `tokenizer.chat_template is not set` | Ministral-3-**Base** has no shipped template. Path-check YAMLs set `chat_template: posttrain/tracks/mistral/configs/templates/ministral3-ultrachat.jinja` and `assistant_message_template: "[/INST]"`. Confirm the jinja is under `tracks/mistral/configs/templates/`. Do not point at Halo's `mistral4` jinja (adds `[MODEL_SETTINGS]`). |
| Banner then exit | Rare; if seen, set `.entrypoint([])` on the image in `halo_app.py` (Halo #223) |
| OOM on distill path check | Expected risk on stock 3B←8B; record as path result — do not replace pruned-student estimates |
| Want argv only | Prefer local `launch_halo.py --dry-run` or Modal `::dry_run` before `::launch` |
| YAML / template / dataset issues on laptop | [`local_sft.py --template-only`](../scripts/local_sft.py) (option 2) before `::launch` — see [`../COMMANDS.md`](../COMMANDS.md) § Preflight ladder |

---

## 10. Quick card

```bash
# setup once
pip install modal && modal setup
modal secret create huggingface HF_TOKEN=<token>

# catalog → local template check → dry-run → launch
python datasets/list_catalog.py --show-halo-dataset general
uv sync --group local
uv run --group local python scripts/local_sft.py \
  --config sft_path_check_minicpm.yaml --template-only
# optional: uv sync --group local --group local-gpu && … --load-4bit
modal run modal/halo_app.py::dry_run \
  --method sft --config path_smoke_gemma4_lora.yaml
modal run modal/halo_app.py::launch \
  --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10
```

## Repeated Qwen4 trials

The shell wrapper mounts the JSONL inputs named by the composed recipes. Experiment
baselines with a pinned revision check the runs volume on CPU before scheduling
evaluation. The evaluator source participates in the key, so changes to that file
require a fresh baseline.

For capped local JSONL experiments, the CPU parser prepares train and held-out
splits. The GPU worker reuses matching splits and records the result in
`meta.json` under `data_selection`. Pinned SFT runs on those splits give Halo's
Arrow map cache a persistent directory under `hf-cache/datasets/halo-maps`.
The `tokenization_cache` field records the directory. Halo decides reuse for
each transform. A directory alone does not establish a cache hit.

For exploratory learning-rate comparisons, run from the checkout root:

```bash
bash posttrain/modal-commands.sh train --track qwen --student qwen4-35b-a3b \
  --domain cyber --adapter lora --split-preset smoke --steps 10 --tag lr-sweep \
  --no-hf-push -- --report-to-none --sweep-lrs 5e-5,1e-4
```

This opt-in path uses one GPU, the image's Halo SFT helpers and trainer, and one
loaded Qwen4 model. It restores the initial LoRA weights and buffers for each
trial, checks frozen parameter versions, and creates a fresh trainer. Only the
learning rate varies. Find adapters under `output/trial-NNN/` and the per-trial
evaluation history in `output/trials.json` on the runs volume. Repeat the chosen
setting with the standard experiment command for a matched evaluation.
