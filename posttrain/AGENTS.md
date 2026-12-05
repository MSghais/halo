# Agent map — Halo competition

Pipeline: `datasets/` → `scripts/compose_config.py` → `configs/` → `modal/halo_app.py::launch` → `modal/release_app.py::evaluate` (`hub/`) → `scripts/build_model_card.py` → `release_app.py::publish`.

## Where things live

| Need | Path |
| --- | --- |
| Active train/eval catalog | `datasets/catalog.yaml` (compose, convert, validate read this only) |
| Candidate inventory | `datasets/candidates/` (`halo_ready: false`; never paste into Halo) |
| Domain builders (e.g. FR packs) | `datasets/fr_regulated/` |
| Halo YAMLs | `configs/` (templates + generated; mounted at `/configs`) |
| Student/teacher registry | `models.yaml` |
| Custom lm-eval tasks | `hub/tasks/<domain>/` |
| Catalog eval id → lm-eval task | `hub/benchmarks.yaml` |
| Model card template | `hub/card_template.md.j2` |
| Modal train / release | `modal/halo_app.py`, `modal/release_app.py` |
| Small-model dataset tests | `small_train/` (not Halo) |
| Run outputs | `runs/` (gitignored logs; Modal volume `halo-competition-runs`) |

A domain spans stages on purpose. Example `fr_regulated`: builder under `datasets/fr_regulated/`, candidate YAML under `datasets/candidates/`, Halo JSONL under `configs/data/fr_regulated/`, lm-eval under `hub/tasks/fr_regulated/`.

## Commands

Run from the repo root. Full card: [`COMMANDS.md`](COMMANDS.md). Modal detail: [`modal/README.md`](modal/README.md).

```bash
python datasets/list_catalog.py --domains
python datasets/list_catalog.py --show-halo-dataset general
uv run --group local python datasets/validate.py --domain general --method sft -n 200
python scripts/compose_config.py compose --method sft --domain general --student ministral3-8b-instruct
python scripts/compose_config.py compose --method sft --domain math --student ministral3-8b-instruct
python scripts/launch_halo.py --method sft --config sft_general_ministral3_8b_instruct.yaml --max-steps 10 --dry-run
HALO_HF_PUSH=0 modal run modal/halo_app.py::parse_config --method sft --config sft_general_ministral3_8b_instruct.yaml
# From Halo repo root (preferred GPU path):
#   whitehalo shell --scratch <large-disk> -- \
#     halo launch sft mistral-ft/configs/sft_general_ministral3_8b_instruct.yaml -n 1 -- \
#       --max_steps=10 --report_to=none
```

## Rules

- Never train on `train_policy: never` (eval / `eval_benchmarks`).
- `mix_weight_intent` is catalog intent; do not paste it as Halo `dataset_ratio`.
- Do not hand-edit `configs/generated/` or `datasets/out/` — rebuild with the scripts.
- Keep CC-BY-NC-SA samples off the Hub.
- Docs under `docs/` start with a date and are not rewritten after they are written.

## Pointers

- [`resources/TRACK.md`](resources/TRACK.md) — Halo / image pins
- [`POSTTRAINING.md`](POSTTRAINING.md) — freeze table, estimand, checklist
- [`.cursor/plans/`](.cursor/plans/) — active work plans
