# Halo Competition — Mistral post-training

Submission tree for the White Circle [Halo Competition](https://whitecircle.com/halo/competition),
**Mistral post-training** track: use Halo to post-train a Mistral model on a task of your choice.

Design direction (~1 GB prune → distill → quantize, then stock 8B→3B distill):
see [`POSTTRAINING.md`](POSTTRAINING.md) and the dated notes under [`docs/`](docs/).
Model discovery across all six vendor families and selected Hugging Face alternatives:
[December 2 model survey and size-band benchmark tables](docs/2026-12-02-model-tracks-size-benchmark-survey.md).
The survey includes 534 publisher repositories and 41 artifact comparisons, with
[YAML evidence and CSV inventories](resources/model-survey-2026-12-02/).
Bands measure weight-file GB, not GPU memory; reported benchmark scores distinguish
the evaluated checkpoint from parent-model proxies for quantized files.

## Status

**Scaffold + Modal launcher.** Own `pyproject.toml` + `uv.lock`. Halo is an **external** CLI
(ECR image via Modal, or a local checkout). Submissions close December 10.

| Gate | State |
| --- | --- |
| Track Rules in [`resources/TRACK.md`](resources/TRACK.md) | stub — provisional `hopper-1.3.0` |
| CPU data preflight (`validate` / `convert` / fixtures) | present — [`datasets/README.md`](datasets/README.md) |
| Modal launcher [`modal/halo_app.py`](modal/halo_app.py) | present — `::parse_config` CPU + `::launch` H100; no GPU run recorded yet |
| Hub release path [`modal/release_app.py`](modal/release_app.py) | present — evaluate / publish |
| Task / sizing frozen in [`POSTTRAINING.md`](POSTTRAINING.md) | blanks — owner fills SE worksheet |
| Path check / prune / recipe smoke / baseline file size | not started — needs credits + TRACK pins |

Agent map (pipeline, where things live, invariants): [`AGENTS.md`](AGENTS.md).

## Why here

Orthogonal competition surface. A result here is **not** H0 / JEPA evidence. Do not import
hypothesis code into this tree. Separable files are Apache-2.0 (competition terms §6.2). Do not
vendor Halo; do not route runs through `slm-tune` or the `tune` dependency group.

## Layout

```text
halo-competition/
├── AGENTS.md / CLAUDE.md   # agent map (symlink)
├── README.md  COMMANDS.md  POSTTRAINING.md
├── models.yaml             # student / teacher registry
├── resources/              # COMPETITION, TERMS, TRACK, surveys
├── datasets/               # catalog.yaml, candidates/, validate/convert, fixtures
├── configs/                # Halo YAMLs + templates/ + generated/
├── scripts/                # compose_config, launch_halo, local_sft, build_model_card
├── modal/                  # halo_app.py (train), release_app.py (eval/publish)
├── hub/                    # benchmarks.yaml, card template, tasks/<domain>/
├── small_train/            # small-model dataset tests on Modal (not Halo)
├── docs/                   # dated notes
└── runs/                   # gitignored logs — not a claim
```

## Datasets

Train / eval catalog (exportable Hub-only v0): [`datasets/`](datasets/). Full command card:
[`COMMANDS.md`](COMMANDS.md).

**Enabled domains (multi train + multi eval):** `general`, `math`, `code`, `finance`,
`language`. Paste-ready mixes today: `general` (UltraChat+Tulu-3) and `math` (OpenR1).
See [`datasets/README.md`](datasets/README.md).

```bash
python datasets/list_catalog.py --domains
python datasets/list_catalog.py --show-domain math
python datasets/list_catalog.py --show-halo-dataset general
```

Never train on `eval` / `eval_benchmarks` with `train_policy: never`. Copy `datasets/` alone into
another hackathon repo if needed.

**Switch domain / student / teacher** without hand-editing YAMLs
([`COMMANDS.md`](COMMANDS.md) §4, registry [`models.yaml`](models.yaml)):

```bash
python scripts/compose_config.py list domains
python scripts/compose_config.py compose \
  --method sft --domain math --student ministral3-3b-base
python scripts/launch_halo.py \
  --method sft --config generated/ministral3-3b-base__math__sft.yaml --dry-run
```

Composed student / teacher / domain runs and the Gemma path smoke log training
metrics to a local Trackio SQLite database (`report_to: trackio`,
`project: halo-competition-modal`) under `HF_HOME/trackio` on the Modal
`hf-cache` volume. Ministral path-check YAMLs stay `report_to: none`.
`--report-to-none` forces that off for one launch. The laptop smoke
(`scripts/local_sft.py`) writes a separate database at `runs/trackio`,
project `halo-competition-local`, including held-out test loss before and after
the steps.

## Halo launch (local image or checkout)

Install Halo beside this repo (pin in [`resources/TRACK.md`](resources/TRACK.md) once known).
`halo launch` runs from the Halo checkout; a relative `output_dir` lands there. Use an absolute
`output_dir` under this workshop (or under a credits volume) and confirm with
`halo launch --dry_run` before the first real step.

```bash
# argv preview (no Halo install required):
python scripts/launch_halo.py \
  --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10 --dry-run
```

## Modal (cloud GPU)

Laptop has no training GPU for the student fine-tune. Use Modal + the Halo ECR image.

**Full CLI (setup, dry-run, SFT, distill, domain mixes, volumes):** [`modal/README.md`](modal/README.md)

```bash
pip install modal && modal setup
modal secret create huggingface HF_TOKEN=<token>

modal run modal/halo_app.py::list_methods
modal run modal/halo_app.py::dry_run \
  --method sft --config path_smoke_gemma4_lora.yaml
# plumbing only — not a Mistral submission:
modal run modal/halo_app.py::launch \
  --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10

# Ministral post-training path checks (after TRACK.md + credits):
modal run modal/halo_app.py::launch \
  --method sft --config sft_path_check.yaml --max-steps 10
modal run modal/halo_app.py::launch \
  --method teacher-distill --config distill_path_check.yaml --max-steps 20
```

Configs live under `configs/` and are mounted at `/configs` in the container.
Outputs go to Modal volume `halo-competition-runs` under `/runs/<run_id>/` (`meta.json` + log).
Do not import `labs/runners/modal` or route through `slm-tune`.

## Non-goals

- JEPA / H0 / any new hypothesis doc
- Mistral optimization track, and every non-Mistral track
- uv package or vendored Halo
- Local RTX 3050 (4 GB) as a training device — scaffold and file-size checks only
