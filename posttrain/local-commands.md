# Local commands: small training tests on this machine

Plain Transformers + PEFT runs on one small GPU (RTX 3050, 4 GB) to see what a dataset does to a
model before a Modal or Halo run. **Not Halo**: no number here is a competition result. Run
everything from `posttrain/`. Details of the runner: [`small_train/README.md`](small_train/README.md).

The shortcut for everything below is [`local-commands.sh`](local-commands.sh):

```bash
bash local-commands.sh help
```

## 1. Check the machine

```bash
bash local-commands.sh check          # GPU, free disk, cached models, which data is local
```

Needs about 1.5 GB of free disk and a free GPU. A dataset that is not already cached is
downloaded. Never use `--save-model` on this disk.

## 2. List models, domains and tracks

```bash
bash local-commands.sh models         # local students + each track's students and teachers
bash local-commands.sh domains        # catalog domains: sector, #train, #eval, Halo-ready
bash local-commands.sh list math      # one domain's entries (✓ trainable here, · not)
bash local-commands.sh preview math_gsm8k_train   # converted rows of a source
```

Local train already converts medicine / alpaca / MetaMath rows at load (no Hub step). To write
JSONL or publish Hub datasets for Halo / Modal:

```bash
bash local-commands.sh convert --entry med_medqa -n 200          # datasets/out/*.messages.jsonl
bash local-commands.sh prepare --domain medicine --limit 200     # convert + public Hub (needs HF_TOKEN)
bash local-commands.sh prepare --domain medicine                 # full train splits
```

Without the script:

| What | Command |
| --- | --- |
| Local students (`small_train`) | `.venv/bin/python -c "import yaml; print(list(yaml.safe_load(open('small_train/students.yaml'))['students']))"` |
| Track students / teachers | `POSTTRAIN_TRACK=mistral .venv/bin/python scripts/compose_config.py list students` (also `teachers`; `qwen` for the other track) |
| Tracks | `ls tracks` (`mistral` = `ft-mistral`, `qwen` = `ft-hf`) |
| Catalog domains | `.venv/bin/python datasets/list_catalog.py --domains` |
| One domain's mix | `.venv/bin/python datasets/list_catalog.py --show-domain math` |
| Domains as small_train sees them | `.venv/bin/python small_train/data.py list` |
| Entries of a domain | `.venv/bin/python small_train/data.py list --domain math` |
| Default evals of a domain | `.venv/bin/python small_train/data.py tasks --domain math` |
| Data already on disk | `.venv/bin/python small_train/data.py cache --domain math` |
| Candidate (unwired) domains | `datasets/candidates/*.yaml`, use their entry ids with `--sources` |

Two registries exist on purpose:

- **Local students** (`small_train/students.yaml`): `smollm2-360m`, `qwen2.5-0.5b`, `qwen3-1.7b`,
  `minicpm5-1b`, `ministral3-3b-base`. Only the first three or four fit this GPU.
- **Track students** (`tracks/<track>/models.yaml`): what Halo trains on Modal (Ministral 3 for
  `mistral`; Qwen3.5 and Qwen3 for `qwen`). The scripts refuse to guess between tracks: pass
  `--track <name>` or set `POSTTRAIN_TRACK`. `small_train` ignores the track.

## Generate teacher-written examples

`synth template` reads a Hub dataset as question and reference-answer rows, asks the configured
reasoning teacher to solve each question, and keeps answers that pass the reference check. The
default source is the pinned Physics split of `TIGER-Lab/WebInstruct-verified`.

```bash
# Use another Hub dataset and its question/answer columns
bash local-commands.sh synth template --domain chemistry \
  --dataset org/questions --dataset-config default --split train --revision <commit> \
  --question-field problem --answer-field solution --source-license apache-2.0 \
  --reasoning-model glm-5.4 --n 100 --no-publish

# Filter a mixed Hub dataset to one category
bash local-commands.sh synth template --domain math \
  --dataset org/mixed-questions --question-field prompt --answer-field target \
  --category-field subject --category algebra --source-license cc-by-4.0 --n 100
```

For a custom dataset, set `--source-license` to the source's actual licence before publishing.
Use a training split; the command refuses split names containing `test`, `eval`, or `valid`.
Use `--no-publish` for a local generation run. Pin `--revision` when you need repeatable source
rows. Outputs go to `datasets/out/synth/<domain>/train.jsonl` and `sidecar.jsonl`; train the
generated SFT rows with `bash local-commands.sh train --jsonl <path> --steps <N>`.

### Compare teachers on the same seeds

`--teacher-fanout` asks every `--teacher-pool` member to solve every seed `--samples` times. Each
attempt goes through the same gold check, judge (verdict plus a 1–5 `score`) and critic as a
normal run. It lands in the sidecar with `teacher`, `teacher_sample` and, when the provider sends
one, the model's reasoning trace in `thinking`. The judge must sit outside the pool, or the run
refuses to start. `--rerun-known` re-solves seeds the local or Hub dataset already holds. With
publishing on, the new attempts are appended to the Hub sidecar next to the old ones, keyed by
teacher. A writer run overwrites its output folder, so give comparison runs their own `--out-root`.

```bash
bash local-commands.sh synth assessment --domain cyber_assessment \
  --teacher-fanout --rerun-known --teacher-pool deepseek-v4-flash,kimi-k3.1-pro \
  --judge-model glm-5.4 --samples 2 --n 50 --no-publish \
  --out-root posttrain/datasets/out/synth-fanout
```

`teacher_compare.jsonl` holds one row per seed: per teacher, the gold matches, judge passes and
scores, each attempt's `Final:` answer, and whether all teachers agree. The run summary prints
the totals for each teacher. Attempts where teachers disagree feed `grpo_offline` and `kto`. A
seed stays out of every export only when no teacher matched its gold (`source_gold_conflict`).

## 3. Run a training test

Defaults: `minicpm5-1b`, QLoRA, 200 training rows, 384 tokens, batch 1, held-out loss before and after.

```bash
bash local-commands.sh smoke                       # 4 steps on UltraChat, about 2 minutes
bash local-commands.sh domain math                 # a whole catalog domain
bash local-commands.sh sources math_gsm8k_train    # chosen entries (comma-separated)
bash local-commands.sh sweep general,math          # one run per domain and per source, then a report
```

### Experiment: base benchmarks, train, tuned benchmarks

One command for the whole before/after test of a domain:

```bash
bash local-commands.sh experiment --domain math --steps 100 --eval-tasks gsm8k --eval-limit 50
bash local-commands.sh experiment --domain math --student qwen2.5-0.5b --steps 100   # domain's default benchmarks
bash local-commands.sh baseline --domain math --tasks gsm8k    # base scores only, no training
bash local-commands.sh experiment --domain math --dry-run      # print both commands
```

It runs three steps and takes the same flags as `train`:

1. **Base benchmarks.** Each task is scored on the untouched model once. The score is saved
   under `small_train/runs/baselines/<student>/<key>/<task>.json` and **reused** by every later
   `baseline`, `experiment` or `train` with the same model, `--eval-limit`, `--seed`, evaluator
   and task files. Only tasks with no saved score run. To force a rerun, delete that task's file.
2. **Training** on the domain, with held-out loss before and after.
3. **Tuned benchmarks** on the same tasks, then a table of base against tuned.

Trackio gets `<run>_base` and `<run>_tuned` entries from the saved base scores, so nothing is
recomputed for the chart. Without `--eval-tasks`, the domain's default benchmarks run (see
`data.py tasks --domain <d>`); for `general` that is `ifeval`, which needs the NLTK fix below.
Base scores for a different `--eval-limit` or `--seed` are a different cache entry.

### Full control: `train` with named flags

```bash
bash local-commands.sh train --domain math --student qwen2.5-0.5b --steps 100 --lr 1e-4 \
  --eval-tasks gsm8k --eval-limit 50 --seed 1 --tag math-qwen
bash local-commands.sh train --sources code_opencodeinstruct_clean --epochs 1 --n-train 400 --lora-r 8
bash local-commands.sh train --domain general --adapter lora --steps 4 --dry-run   # print only
bash local-commands.sh experiment --domain insurance --preset smoke --dry-run
```

It needs `--domain` or `--sources`; everything else has a default. A flag you pass overrides the
default. The run's log goes to `small_train/runs/last-train.log` and the terminal shows the
before/after lines.

**Shared with `modal-commands.sh`** (same words; local still emits `--mode` / `--student` to
`local_run.py`):

| Flag | Default | Meaning |
| --- | --- | --- |
| `--student` / `--model` | `minicpm5-1b` | Model; see `models` |
| `--adapter` / `--mode` | `qlora` | `lora`, `qlora`, or `full` (training mode, not a budget) |
| `--domain` | required for presets | Catalog domain |
| `--method sft` | that default | Other methods need Modal |
| `--data catalog\|synth` | `catalog` | `synth` maps to `datasets/out/synth/<domain>/train.jsonl` |
| `--preset` | none | Budget (`smoke` / `pilot` / `full`) on `experiment`/`baseline` only; stack presets need Modal |
| `--steps` | 0 | Optimizer steps; 0 means train `--epochs` |
| `--train-limit` / `--n-train` | 200 | Training rows (`full` = no cap) |
| `--heldout-limit` / `--n-eval` | 50 | Held-out loss rows |
| `--eval-limit` | 50 | Examples per benchmark task (`full` / `0` = no cap) |
| `--eval-tasks` / `--tasks` | none | lm-eval benchmark before/after; without it, loss only |
| `--eval-spec PATH` | none | On `experiment`/`baseline`, load Halo eval YAML → tasks + limit |
| `--lr`, `--lora-r`, `--lora-alpha`, `--max-length`, `--epochs`, `--seed`, `--tag` | see `help` | Same names as Modal; local passes them to `local_run.py` |
| `--dry-run` | off | Print the command without running it |

**Local only:**

| Flag | Default | Meaning |
| --- | --- | --- |
| `--sources` / `--jsonl` / `--domains-multiple` / `--dataset-dir` | — | What to train on (one required with `--domain`) |
| `--prepare-only`, `--dataset-output`, `--eval-points`, `--extra-tasks` | see `help` | Local mixture / forgetting-guard knobs |

`experiment` and `baseline` accept the same shared flags. `--preset` sets numeric caps from
`tracks/<track>/presets/<domain>.yaml`. `--eval-spec` loads tasks and limit from a Halo eval
YAML; explicit `--eval-tasks` / `--eval-limit` still win. Flags that only Modal can honor
(`--teacher`, `--track`, …) are refused with a pointer to `modal-commands.sh`.

Steps are optimizer steps: `--steps 100` with batch 1 and accumulation 4 reads 400 rows, so
`--n-train` must cover that or the run ends earlier.

### Shortcuts and environment variables

The shortcuts below use environment variables for the same settings:

```bash
STUDENT=qwen2.5-0.5b bash local-commands.sh domain math
N_TRAIN=400 N_EVAL=100 EVAL_POINTS=6 bash local-commands.sh domain general
EVAL_TASKS=gsm8k EVAL_LIMIT=50 bash local-commands.sh domain math     # benchmark before/after
bash local-commands.sh domain math --seed 1                           # extra flags go to local_run.py
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `STUDENT` | `minicpm5-1b` | Key in `small_train/students.yaml` (`--model` is the same) |
| `MODE` | `qlora` | `lora`, `qlora` or `full` (`--adapter` is the same; only `qlora` fits `minicpm5-1b`) |
| `N_TRAIN` / `N_EVAL` | 200 / 50 | Rows in total, split equally across sources |
| `MAX_LENGTH` | 384 | Longer rows are cut; their answer may be dropped |
| `EVAL_POINTS` | 4 | Held-out evaluations during training |
| `EVAL_TASKS` / `EVAL_LIMIT` | empty / 50 | lm-eval tasks; empty means loss only |
| `TAG` | `local-<date>` | Groups runs for `report` |
| `POSTTRAIN_TRACK` | `mistral` | Track whose `presets/<domain>.yaml` `--preset` reads |

Equivalent raw command (what the script runs):

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python small_train/local_run.py train --student minicpm5-1b --mode qlora --domain math \
  --n-train 200 --n-eval 50 --max-length 384 --batch-size 1 --grad-accum 4 --eval-batch-size 2 \
  --eval-points 4 --skip-lm-eval --tag my-tag
```

Memory: if it runs out, lower `MAX_LENGTH` (for example 256). Do not raise the batch size.

## 4. Read the results

```bash
bash local-commands.sh report my-tag       # table: loss base→tuned per source, benchmarks
bash local-commands.sh logs <run id part>  # step table of one run
bash local-commands.sh runs                # runs in Trackio
bash local-commands.sh trackio             # local GPU dashboard at http://127.0.0.1:7860
bash local-commands.sh trackio-modal --show  # pull Halo ft-mistral DB then open it
# small-train cells: bash scripts/pull_trackio_modal.sh --small-train --show
```

Output files: `small_train/results/<tag>.{md,csv,json}`, `small_train/runs/<run id>/result.json`, and the
latest logs `small_train/runs/last-baseline.log` and `last-train.log`.

**Trackio.** By default (`--trackio-run stable`) the sidebar name is
`<model>_<domain>[_src-<sources>]_<mode>` with no stamp: re-running the same recipe
overwrites that run and its `_base` / `_tuned` score arms. Pass `--trackio-run unique`
to keep stamped history. Artifact folders under `runs/` stay stamped either way. Use
**Group by** `domain` in the sidebar for train curves (`loss`, `perplexity`,
`tokens_seen`, `tokens_per_second`, …) and score arms (`score/loss/...`,
`score/perplexity/...`, tuned `score/delta/loss/...`).

How to read a run:

- Held-out loss falling means the model learned the data's style. It is measured on the same
  source, so it does not show a better model.
- A benchmark gain needs enough questions (at least 100) and a second seed before you trust it.
  GSM8K `strict-match` mostly rewards the `####` answer format; read it beside `flexible-extract`.
- Check `data.train` in `result.json` for rows dropped as too long.

## 5. Known limits

- `ifeval` fails until `~/nltk_data` is private: `chmod go-w ~/nltk_data`.
- `experiment` with no `--eval-tasks` on `code` runs benchmarks that execute model-written code: always pass `--eval-tasks`.
- Code evals (`humaneval`, `mbpp`) run model-written code on your machine: leave `EVAL_TASKS` empty for `code`.
- Licences are not filtered: Alpaca and UGC scripts are non-commercial, Tulu-3 is ODC-BY. Check before using a source for the submission.
- Marketing/copywriting sources (`datasets/candidates/marketing_comms.yaml`) do not load yet: the converter lacks the `prompt_completion` format and ignores `data_files`.

## 6. Then Modal and Halo

After a local result looks right, follow the preflight ladder in [`COMMANDS.md`](COMMANDS.md#2-preflight-ladder-local-option-2--modal-halo):
`compose_config.py compose` → `launch_halo.py --dry-run` → Modal `::parse_config` → `::dry_run` → a short `::launch`.
The same `small_train` flags also run on Modal GPUs: `uv run modal run small_train/modal_app.py::train --domain math --mode lora`.
