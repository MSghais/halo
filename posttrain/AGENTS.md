# Agent map — Halo competition post-training

Shared workshop for the `ft-*` tracks. Shared stages live at the top of `posttrain/`; each track's model registry, Halo YAMLs and freeze notes live under `tracks/<track>/` (`mistral`, `gemma`, and `qwen` today). Pass `--track gemma` or set `POSTTRAIN_TRACK=gemma` to select Gemma. Branch merges: [`docs/2026-12-11-track-branch-workflow.md`](docs/2026-12-11-track-branch-workflow.md).

Pipeline: `datasets/` → `scripts/compose_config.py` → `tracks/<track>/configs/` → `modal/halo_app.py::launch` (or `halo launch` in a local Halo container) → `modal/release_app.py::evaluate` (`hub/`) → `scripts/build_model_card.py` → `release_app.py::publish`.

## Where things live

| Need | Path |
| --- | --- |
| Paths and track resolution (one home) | `layout.py` (`load_track`, `checkout_relative`, `run_config_path`) |
| `halo launch` argv (local preview and Modal) | `launch.py` |
| Track settings: manifest id, Halo image, Modal GPU | `tracks/<track>/track.yaml` |
| Student/teacher registry | `tracks/<track>/models.yaml` |
| Halo YAMLs | `tracks/<track>/configs/` (templates/ + generated/, gitignored) |
| Track pins / freeze table | `tracks/<track>/TRACK.md`, `tracks/<track>/POSTTRAINING.md` |
| Active train/eval catalog | `datasets/catalogs/` (compose, convert, validate merge this only) |
| Candidate inventory | `datasets/candidates/` (`halo_ready: false`; never paste into Halo) |
| Domain builders (e.g. FR packs) | `datasets/fr_regulated/` |
| Generated Halo JSONL | `datasets/out/` (gitignored; rebuild with the scripts) |
| Custom lm-eval tasks | `hub/tasks/<domain>/` (`aa_intelligence/`: LLM-judged HLE / Omniscience) |
| Agentic eval drivers (Terminal-Bench, AutomationBench, Briefcase) | `hub/agentic/` |
| OpenAI-compatible providers (OpenAI, Baseten, Nebius, OpenRouter): registry, endpoint, retrying client | `providers/` (keys in a gitignored `.env`; `.env.example`) |
| Web search + page extraction (Tavily; cache, domain/licence allowlist), keys in `.env` | `websearch/` (`licensing.yaml`) |
| Catalog eval id → lm-eval task | `hub/benchmarks.yaml` |
| Model card template | `hub/card_template.md.j2` |
| Modal train / release | `modal/halo_app.py`, `modal/release_app.py`, `modal/agent_eval_app.py` (agentic evals) |
| Small-model dataset tests | `small_train/` (not Halo) |
| Run outputs | `runs/` (gitignored logs; Modal volume `halo-competition-runs`) |

A domain spans stages on purpose. Example `fr_regulated`: builder under `datasets/fr_regulated/`, candidate YAML under `datasets/candidates/`, Halo JSONL under `datasets/out/fr_regulated/`, lm-eval under `hub/tasks/fr_regulated/`.

## One path scheme

Paths inside a Halo YAML are checkout-relative (`posttrain/tracks/mistral/configs/templates/…`, `posttrain/datasets/out/…`) and resolve from the repo root. The repo root is `/workspace` in a local Halo container (`-v $(pwd):/workspace -w /workspace`) and on Modal, where the apps mount `posttrain/` at `/workspace/posttrain` beside the image's Halo. Never write `/configs/…` or another mount-specific path into a YAML.

The track comes from `--track`, else `$POSTTRAIN_TRACK`, else the only directory under `tracks/`. With more than one track the scripts and Modal apps refuse to guess.

## Commands

Workshop commands run from `posttrain/` (the uv project); the scripts find their files from their own location. `halo launch` runs from the repo root. Full card: [`COMMANDS.md`](COMMANDS.md). Modal detail: [`modal/README.md`](modal/README.md).

```bash
python datasets/list_catalog.py --domains
python datasets/list_catalog.py --show-halo-dataset general
uv run --group local python datasets/validate.py --domain general --method sft -n 200
python scripts/compose_config.py compose --method sft --domain general --student ministral3-8b-instruct
python scripts/compose_config.py compose --method sft --domain math --student ministral3-8b-instruct
python scripts/launch_halo.py --method sft --config sft_general_ministral3_8b_instruct.yaml --max-steps 10 --dry-run
HALO_HF_PUSH=0 modal run modal/halo_app.py::parse_config --method sft --config sft_general_ministral3_8b_instruct.yaml
# From the Halo repo root (local GPU path):
#   whitehalo shell --scratch <large-disk> -- \
#     halo launch sft posttrain/tracks/mistral/configs/sft_general_ministral3_8b_instruct.yaml -n 1 -- \
#       --max_steps=10 --report_to=none
```

## Adding a track

1. `tracks/<model>/track.yaml` with `track_id` (`ft-<model>`, the manifest's `track`), `halo_image` (`hopper-*` for H100/H200, `blackwell-*` for B200/B300) and `gpu`.
2. `tracks/<model>/models.yaml` and `tracks/<model>/configs/templates/{sft_base,distill_base,dpo_base,grpo_offline_base}.yaml` with that family's LoRA targets.
3. Each submission is its own branch from `work` (itself descended from `competition`) with its own `competition/submission.yaml`; this folder is shared, the manifest is not. Merge with `bash scripts/track_branches.sh sync <branch>`. Commands: [`docs/2026-12-11-track-branch-workflow.md`](docs/2026-12-11-track-branch-workflow.md).

## Rules

- Never train on `train_policy: never` (eval / `eval_benchmarks`).
- `mix_weight_intent` is catalog intent; do not paste it as Halo `dataset_ratio`.
- Do not hand-edit `tracks/*/configs/generated/` or `datasets/out/` — rebuild with the scripts.
- Keep CC-BY-NC-SA samples off the Hub.
- Docs under `docs/` start with a date and are not rewritten after they are written.
- Modal runs the Halo the image holds, not this checkout's `halo/`. A track that needs the branch's Halo (Muse support, say) launches from a local Halo container until the Modal apps mount it.

## Pointers

- [`tracks/mistral/TRACK.md`](tracks/mistral/TRACK.md) — Mistral Halo / image pins
- [`tracks/mistral/POSTTRAINING.md`](tracks/mistral/POSTTRAINING.md) — freeze table, estimand, checklist
- [`tracks/gemma/TRACK.md`](tracks/gemma/TRACK.md) — Gemma 4 E2B Halo / image pins (`ft-gemma`)
- [`tracks/nemotron/TRACK.md`](tracks/nemotron/TRACK.md) — Nemotron 3.5 Lightning EP8 pins and finance / accounting / admin / worker domains (`ft-nemotron`)
- [`.cursor/plans/`](.cursor/plans/) — active work plans
