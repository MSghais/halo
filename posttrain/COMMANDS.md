# Halo competition — operator commands

Run workshop commands from **`posttrain/`** (the uv project; the scripts find their files from
their own location, so `python posttrain/scripts/…` from the repo root works too). Halo training is
`halo launch` inside White Circle’s image, on Modal or in a local Halo container, run from the
**repo root**. Track files (models, YAMLs) live under `tracks/<track>/`; `--track` /
`POSTTRAIN_TRACK` pick one when there is more than one.

| Piece | Ready now? |
| --- | --- |
| Dataset catalog (domains / sectors) | Yes — [`datasets/catalog.yaml`](datasets/catalog.yaml) |
| List domains / `halo_ready` entries | Yes — `datasets/list_catalog.py` |
| Data validate / convert (CPU) | Yes — `datasets/validate.py`, `convert.py`, `capture_fixtures.py` |
| Prepare non-ready domain → Hub | Yes — `datasets/prepare.py` (auto from `modal-commands.sh train`; also `local-commands.sh prepare`) |
| Local convert / prepare | Yes — `local-commands.sh convert|prepare` (CPU; local train converts at load too) |
| Local preflight (option 2) | Yes — [`scripts/local_sft.py`](scripts/local_sft.py) (not Halo) |
| Modal `::parse_config` (CPU) | Yes — HaloArgumentParser; `parse_fail_bad_key.yaml` must FAIL |
| Modal + Halo path smoke (Gemma 4 E2B) | Yes — plumbing, not a Mistral claim |
| Ministral SFT / distill path checks | Configs yes; run after TRACK pins + credits |
| Multi-student × multi-domain compose | Yes — `scripts/compose_config.py` + `tracks/mistral/models.yaml` |
| Prune / recipe smoke / 2 bpw baseline | Not yet (Dec 1+ gates) |

More: [README.md](README.md) · [datasets/README.md](datasets/README.md) ·
[**modal/README.md**](modal/README.md) (full Modal CLI for post-training) ·
[tracks/mistral/POSTTRAINING.md](tracks/mistral/POSTTRAINING.md).

Track branches (`work` plus `ft-gemma`, `ft-inkling`, `ft-hf`): [`scripts/track_branches.sh`](scripts/track_branches.sh).
`status`, `new`, `sync`, and `land`. The script commits the merge and does not push.
Workflow: [December 11 track branches](docs/2026-12-11-track-branch-workflow.md).

---

## Enabled domains / sectors (catalog v1 — multi train + multi eval)

Each **domain** can list several train sources and several eval benchmarks
(`domains:` in [`datasets/catalog.yaml`](datasets/catalog.yaml), same idea as
catalog domain mixes).

| domain | sector | #train | #eval | Paste into Halo today |
| --- | --- | --- | --- | --- |
| **general** | general | 3 | 1 (IFEval) | UltraChat + Tulu-3 list (Alpaca excluded until converted) |
| **math** | education | 5 | 2 (GSM8K test, MATH-500) | OpenR1 only until MetaMath/Hendrycks/GSM8K-train convert |
| **code** | software | 1 | 2 (HumanEval, MBPP) | No — convert alpaca first |
| **finance** | finance | 1 | 1 (MMLU finance bundle) | No — prepare messages first |
| **language** | europe | 0 | 1 (FrenchBench suite) | Eval-only |
| **physics** / **engineering** / **biology** | science | 2 each | 2–3 (SuperGPQA per field, `hub/tasks/science`) | No — filter + convert first |
| **medicine** | healthcare | 3 (MedMCQA, MedQA, FrenchMedMCQA train) | 5 (MedQA primary; MedMCQA, MMLU-Pro health, FrenchMedMCQA secondary; MMLU clinical guard) | No — multiple-choice columns; small_train converts them at load |
| **science** (umbrella) | science | 6 | 6 | No — MoT science needs licence check + num_tokens filter |
| **fr_regulated** | europe | 5 (insurance-weighted) | 5 domain + FR guard | Yes — `datasets/out/fr_regulated/pilot_mix_train.jsonl` |
| **insurance** / **banking** / **health_docs** / **admin** / **utilities** | regulated FR | 1 each | 1 + FR guard | Yes — per-domain JSONL under `datasets/out/fr_regulated/` |

---

## 1. List the catalog

```bash
# atomic sources
python datasets/list_catalog.py
python datasets/list_catalog.py --halo-ready
python datasets/list_catalog.py --domain math

# domain mixes (multi train + multi eval)
python datasets/list_catalog.py --domains
python datasets/list_catalog.py --show-domain general
python datasets/list_catalog.py --show-domain math

# halo_dataset for an entry or a whole domain mix
python datasets/list_catalog.py --show-halo-dataset chat_ultrachat
python datasets/list_catalog.py --show-halo-dataset general
python datasets/list_catalog.py --show-halo-dataset math

python datasets/list_catalog.py --domains --json
```

---

## 2. Preflight ladder (local option 2 → Modal Halo)

Halo is **not** a default Python dep of this workshop. Training runs as `halo launch` inside
White Circle’s ECR image via Modal ([`modal/README.md`](modal/README.md)). Local
[`local_sft.py`](scripts/local_sft.py) only catches tokenizer /
chat-template / dataset / LoRA issues on a 4–8 GB card before you spend credits.
**Local LoRA ≠ Halo acceptance.** Optional `uv sync --group halo` installs `whitehalo`
for mount-aware `--dry-run` only (no `doctor`/`setup` on SM86).

1. Catalog → paste `halo_dataset` into a YAML under `tracks/mistral/configs/` (never paste `mix_weight_intent` as `dataset_ratio`).
2. `datasets/validate.py` (CPU) + optional `convert.py` for alpaca/MetaMath/GSM8K-train.
3. `launch_halo.py … --dry-run` (argv only) and/or `whitehalo launch … --dry-run` (mount warnings).
4. Local stand-in: `--template-only`, then optional `--load-4bit` on MiniCPM.
5. `modal …::parse_config` (CPU HaloArgumentParser) then `::dry_run` (argv only).
6. `modal …::launch` path smoke (Gemma 4 E2B), then Ministral path checks after TRACK + credits.

```bash
# 1) catalog
python datasets/list_catalog.py --show-halo-dataset general

# 2) data / config checks (CPU)
uv sync --group local
uv run --group local python datasets/validate.py --domain general --method sft -n 200
uv run --group local python datasets/validate.py --config tracks/mistral/configs/sft_path_check.yaml --skip-overlap

# optional whitehalo mount preview (no GPU)
uv sync --group halo
(cd .. && uv run --project posttrain --group halo \
  whitehalo launch sft posttrain/tracks/mistral/configs/path_smoke_gemma4_lora.yaml --dry-run)

# 3) argv preview (no Halo install)
python scripts/launch_halo.py \
  --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10 --dry-run

# 4) local option-2 preflight
uv run --group local python scripts/local_sft.py \
  --config sft_path_check_minicpm.yaml --template-only
# optional: Ministral Base jinja + masking on CPU (no model train)
uv run --group local python scripts/local_sft.py \
  --config sft_path_check.yaml --template-only
# optional 4-bit LoRA on a 4–8 GB GPU (pulls CUDA torch — large)
uv sync --group local --group local-gpu
uv run --group local --group local-gpu python scripts/local_sft.py \
  --config sft_path_check_minicpm.yaml --steps 10 --max-length 384 --load-4bit
# local Trackio DB for that smoke (held-out test loss before → after). Not the Modal project.
TRACKIO_DIR=runs/trackio uv run --group local trackio show --project halo-competition-local

# 5–6) Modal — full flag reference: modal/README.md
modal run modal/halo_app.py::parse_config \
  --method sft --config path_smoke_gemma4_lora.yaml
# Must FAIL (planted bad key):
modal run modal/halo_app.py::parse_config \
  --method sft --config parse_fail_bad_key.yaml
modal run modal/halo_app.py::dry_run \
  --method sft --config path_smoke_gemma4_lora.yaml
modal run modal/halo_app.py::launch \
  --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10

# Ministral path checks (after TRACK.md + credits)
modal run modal/halo_app.py::launch \
  --method sft --config sft_path_check.yaml --max-steps 10
modal run modal/halo_app.py::launch \
  --method teacher-distill --config distill_path_check.yaml --max-steps 20
```

Ministral-3-**Base** needs `chat_template: posttrain/tracks/mistral/configs/templates/ministral3-ultrachat.jinja`
and `assistant_message_template: "[/INST]"` (already in the path-check YAMLs). Do not
point at Halo’s `mistral4` jinja (`[MODEL_SETTINGS]`).

---

## 2b. Use a domain (multi-dataset) in a Halo YAML

1. Inspect the mix: `--show-domain <name>` / `--show-halo-dataset <name>`.
2. Paste the domain `halo_dataset` **list** into `tracks/mistral/configs/<your>.yaml`.
3. Keep every `eval_benchmarks` ref **out** of `dataset:` (`train_policy: never`).
4. Follow §2 preflight ladder.

Example — general mix (two train Hub sets):

```yaml
dataset:
- HuggingFaceH4/ultrachat_200k@train_sft
- allenai/tulu-3-sft-mixture
conversation_field: messages
```

Path configs today:

| Config | Catalog train id | Domain |
| --- | --- | --- |
| `path_smoke_gemma4_lora.yaml` | `chat_ultrachat` | general |
| `sft_path_check.yaml` | `chat_ultrachat` | general |
| `distill_path_check.yaml` | `instruct_tulu3` | general |
| `sft_path_check_minicpm.yaml` | `chat_ultrachat` | general |
| `distill_path_check_minicpm.yaml` | `instruct_tulu3` | general |

To point a **new** recipe at math (OpenR1) once you add a YAML:

```yaml
# e.g. tracks/mistral/configs/sft_math_openr1.yaml — not shipped yet
dataset: open-r1/OpenR1-Math-220k
conversation_field: messages
```

Then:

```bash
python datasets/list_catalog.py --show-halo-dataset math_openr1
python scripts/launch_halo.py \
  --method sft --config sft_math_openr1.yaml --max-steps 10 --dry-run
```

---

## 2c. Test datasets on a small model first (`small_train/`)

Before an H100 Halo run, rank domain mixes and single sources on a 0.4–1.7B student
with LoRA / QLoRA / full FT on L4 / L40S. Each run reports held-out loss and the domain's
lm-eval tasks, base → tuned. Not Halo; never a claim. Details:
[`small_train/README.md`](small_train/README.md).

```bash
uv run python small_train/data.py list
uv run modal run small_train/modal_app.py::train --domain math --mode lora
uv run modal run small_train/modal_app.py::sweep --domains general,math,finance \
    --modes lora,qlora,full --per-source --tag dec02-a
uv run modal run small_train/modal_app.py::report --tag dec02-a
```

---

## 3. Export the catalog

```bash
cp -a datasets /path/to/hackathon-repo/datasets
# optional: also copy a track's configs that paste halo_dataset snippets
cp -a tracks/mistral/configs /path/to/hackathon-repo/configs
```

---

## 4. Switch domain / student / teacher (compose CLI)

Domains stay in [`datasets/catalog.yaml`](datasets/catalog.yaml). Students and teachers live in
[`tracks/mistral/models.yaml`](tracks/mistral/models.yaml). Compose writes a Halo
YAML under `tracks/mistral/configs/generated/` (gitignored) plus a `.meta.json` sidecar. No Modal launch from
`matrix` — print argv only.

```bash
# list
python scripts/compose_config.py list domains
python scripts/compose_config.py list students
python scripts/compose_config.py list teachers
python scripts/compose_config.py show domain math

# one cell
python scripts/compose_config.py compose \
  --method sft --domain math --student ministral3-3b-base
# French regulated-document pilot (3B first; same mix for 8B/14B)
# JSONL is gitignored — rebuild before train / eval
python datasets/fr_regulated/build_examples.py
python scripts/compose_config.py compose \
  --method sft --domain fr_regulated --student ministral3-3b-base
python scripts/compose_config.py compose \
  --method teacher-distill --domain general --student ministral3-3b-base \
  --teacher ministral3-8b-base

# dry-run argv (flat or generated/ path)
python scripts/launch_halo.py \
  --method sft --config generated/ministral3-3b-base__math__sft.yaml --dry-run

# all halo_ready domains × students (× compatible teachers for distill)
python scripts/compose_config.py matrix --method sft
```

Rules:

- Domains with `halo_ready: false` need `datasets/prepare.py` first (convert + public Hub
  publish; writes `datasets/out/ready/<domain>.yaml`). `modal-commands.sh train` runs
  prepare automatically unless `--no-prepare`. Compose reads that sidecar; it still
  refuses when the sidecar is missing.
- Distill **refuses** `tokenizer_family` mismatch.
- Never put `eval_benchmarks` into `dataset:` (`train_policy: never`).
- Modal `::launch` stays one cell per call; `matrix` only writes YAMLs + prints argv.
- Still no `slm-tune` / JEPA / H0 imports.

---

## Environment (standalone uv project)

```bash

uv sync                                    # modal + pyyaml: catalog lister, argv helper, Modal launcher
uv sync --group local                      # transformers/datasets: local_sft + validate/convert
uv sync --group local --group local-gpu    # + torch/peft/bnb for --load-4bit (large CUDA wheels)
uv sync --group halo                      # whitehalo==1.3.0 launcher only (dry-run mount warnings)
uv run modal run modal/halo_app.py::list_methods
```

Halo training is not a default dependency (Modal image or separate checkout). Optional
`halo` group is the lightweight `whitehalo` launcher only — skip `whitehalo doctor` /
`setup` on RTX 3050 (SM86); images are Hopper/Blackwell. Do not vendor
[whitecircle/halo](https://github.com/whitecircle/halo) into this tree. Modal runs need
`modal setup` once and a `huggingface` Modal secret. Prefer Modal Image Builder ≥
`2025.06` (Halo `human-docs/modal.md`).
