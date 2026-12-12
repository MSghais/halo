# Halo Competition — post-training workshop

Shared tree for the White Circle [Halo Competition](https://whitecircle.com/halo/competition)
**post-training** (`ft-*`) tracks: one dataset catalog, eval tasks, compose / launch scripts and
Modal apps, with each track's models, Halo YAMLs and freeze notes under `tracks/<track>/`.
Active track: **Mistral** ([`tracks/mistral/`](tracks/mistral/)).

Mistral design direction (~1 GB prune → distill → quantize, then stock 8B→3B distill):
see [`tracks/mistral/POSTTRAINING.md`](tracks/mistral/POSTTRAINING.md) and the dated notes under [`docs/`](docs/).
Model discovery across all six vendor families and selected Hugging Face alternatives:
[December 2 model survey and size-band benchmark tables](docs/2026-12-02-model-tracks-size-benchmark-survey.md).
The survey includes 534 publisher repositories and 41 artifact comparisons, with
[YAML evidence and CSV inventories](resources/model-survey-2026-12-02/).
Bands measure weight-file GB, not GPU memory; reported benchmark scores distinguish
the evaluated checkpoint from parent-model proxies for quantized files.

## Status

Workshop inside the Halo Competition checkout. Own `pyproject.toml` + `uv.lock` for helpers
only — Halo training uses the Halo image / this checkout's `halo/`.

| Gate | State |
| --- | --- |
| Manifest track | `ft-mistral` — [`../competition/submission.yaml`](../competition/submission.yaml) |
| Pins | [`tracks/mistral/TRACK.md`](tracks/mistral/TRACK.md) — primary student 8B Instruct BF16 |
| CPU data preflight | [`datasets/README.md`](datasets/README.md) — `general` + `math` fixtures PASS |
| Committed recipes | `tracks/mistral/configs/sft_general_ministral3_8b_instruct.yaml`, `tracks/mistral/configs/sft_math_ministral3_8b_instruct.yaml` |
| Modal launcher | [`modal/halo_app.py`](modal/halo_app.py) — mounts `posttrain/` at `/workspace/posttrain`, image + GPU from `track.yaml`; Trackio and a private Hub push on by default |
| Task / sizing freeze | [`tracks/mistral/POSTTRAINING.md`](tracks/mistral/POSTTRAINING.md) — still blanks |
| Measured before/after | not started |

Agent map: [`AGENTS.md`](AGENTS.md).

Submission workflow: [December 8 methodology](docs/2026-12-08-halo-submission-methodology.md)
covers shared development, experiment evidence and pending readiness fixes.
Day-to-day branch merges (`work` into `ft-gemma`, `ft-inkling`, and the rest):
[December 11 track branches](docs/2026-12-11-track-branch-workflow.md).

For cloud training, use `bash posttrain/modal-commands.sh help` from the repository root.
The [Modal guide](modal/README.md#matched-beforeafter-experiments) shows model/domain selection
and commands for training or a complete baseline, training and evaluation experiment.

## Why here

Separable files are Apache-2.0 (competition terms §6.2). Do not vendor a second Halo copy;
launch with `halo launch` / `whitehalo` from the repo root, or with the Modal apps, which mount
`posttrain/` beside the Halo in White Circle's image.

## One path scheme, local and Modal

Halo YAMLs name files checkout-relative (`posttrain/tracks/mistral/configs/templates/…`,
`posttrain/datasets/out/…`), resolved from the repo root:

| Where | Repo root | How `posttrain/` gets there |
| --- | --- | --- |
| Local Halo container (`whitehalo shell`, or `docker run -v $(pwd):/workspace -w /workspace`) | `/workspace` | the whole checkout is mounted |
| Modal (`modal/halo_app.py`, `modal/release_app.py`) | `/workspace` | `posttrain/` mounted at `/workspace/posttrain` |

The track comes from `--track`, else `$POSTTRAIN_TRACK`, else the only directory under `tracks/`.
Its `track.yaml` names the manifest track id, the Halo image and the Modal GPU.

## Layout

```text
posttrain/                  # lives inside halo-private (Halo competition fork)
├── AGENTS.md / CLAUDE.md
├── README.md  COMMANDS.md
├── layout.py               # paths + track resolution (one home)
├── launch.py               # `halo launch` argv (local preview and Modal)
├── tracks/
│   └── mistral/
│       ├── track.yaml      # track_id, halo_image, gpu
│       ├── models.yaml     # student / teacher registry (8B Instruct first)
│       ├── configs/        # Halo YAMLs + templates/ + generated/ (gitignored)
│       └── TRACK.md  POSTTRAINING.md
├── datasets/               # catalogs/, candidates/, validate/convert, fixtures, out/ (gitignored)
├── scripts/                # compose_config, launch_halo, local_sft, build_model_card
├── modal/                  # halo_app.py (train), release_app.py (eval/publish)
├── hub/                    # benchmarks.yaml, card template, tasks/<domain>/
├── small_train/            # small-model tests (not the Halo submission)
├── resources/              # surveys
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
([`COMMANDS.md`](COMMANDS.md) §4, registry [`tracks/mistral/models.yaml`](tracks/mistral/models.yaml)):

```bash
python scripts/compose_config.py list domains
python scripts/compose_config.py compose \
  --method sft --domain math --student ministral3-3b-base
python scripts/launch_halo.py \
  --method sft --config generated/ministral3-3b-base__math__sft.yaml --dry-run
```

Each Modal run belongs to an **arm**: the config stem, plus `__<variant>` when
`--overrides` change the recipe (`--variant` is then required). Its run id is
`<arm>@<UTC stamp>`. Committed YAMLs keep `report_to: none`, as the competition's
rerun needs. `::launch` logs each run to a Trackio SQLite under
`/runs/<run id>/trackio` (project = the track id, e.g. `ft-mistral`; run = the run
id), with no Hugging Face Space, and pushes the model to a private Hub repo
(`--no-trackio`, `HALO_HF_PUSH=0` to skip). Details: [`modal/README.md`](modal/README.md). The laptop smoke
(`scripts/local_sft.py`) writes a separate database at `trackio-halo`,
project `halo-competition-local`, including held-out test loss before and after
the steps. Open the synced dashboard with `bash scripts/pull_trackio_modal.sh --show`.
The project selector lists the downloaded tracks and local smoke runs. Older laptop
runs remain in `runs/trackio`. See [benchmark results and local sync](modal/README.md#benchmark-results-and-local-sync).

## Halo launch (local Docker image)

Run Halo from the repo root in White Circle's image, on a GPU host (H100/H200 → `:hopper`,
B200/B300 → `:blackwell`; the image tag for Modal is in `tracks/<track>/track.yaml`). Point the
caches and `--output_dir` at a large scratch volume, never the repo tree.

```bash
# from the Halo repo root; compose first if the config is generated/
python posttrain/scripts/launch_halo.py --method sft \
  --config sft_general_ministral3_8b_instruct.yaml --dry-run          # argv preview, no GPU
whitehalo shell --scratch <large-disk-dir> -- \
  halo launch sft posttrain/tracks/mistral/configs/sft_general_ministral3_8b_instruct.yaml -n 1 -- \
    --max_steps=10 --report_to=none --output_dir=<large-disk-dir>/runs/sft-general
```

Without `whitehalo`, the standard Halo launch (repo-root `CLAUDE.md`) mounts the checkout at
`/workspace` with `-w /workspace`; the same checkout-relative config path works there.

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

Configs live under `tracks/<track>/configs/`; the apps mount `posttrain/` at `/workspace/posttrain`
and run from `/workspace`. Pick the track with `POSTTRAIN_TRACK=<track>` once there is more than one.
Outputs go to Modal volume `halo-competition-runs` under `/runs/<run_id>/` (`meta.json` + log).
Do not import `labs/runners/modal` or route through `slm-tune`.

## Non-goals

- JEPA / H0 / any new hypothesis doc
- Optimization (`opt-*`) tracks
- uv package or vendored Halo
- Local RTX 3050 (4 GB) as a training device — scaffold and file-size checks only
