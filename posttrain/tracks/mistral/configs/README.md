# Configs

Mistral track YAML recipes for `halo launch`. Paths inside them are checkout-relative and
resolve from the repo root (`/workspace` in a local Halo container and on Modal, which mounts
`posttrain/` at `/workspace/posttrain`: [`modal/README.md`](../../../modal/README.md)). Prefer absolute `--output_dir` via
`halo_app.py` (relative dirs land under `/workspace` in the image).

Do not invent Halo keys. Start from Halo `examples/` field sets (comments kept where useful).
Train sides map to [`datasets/catalog.yaml`](../../../datasets/catalog.yaml):
`path_smoke` / `sft_path_check` → `chat_ultrachat`; `distill_path_check` → `instruct_tulu3`.

Ministral-3-**Base** has no shipped `chat_template`. Path-check YAMLs set
`chat_template: posttrain/tracks/mistral/configs/templates/ministral3-ultrachat.jinja` and
`assistant_message_template: "[/INST]"` ([`templates/`](templates/)).

| File | Method | Role |
| --- | --- | --- |
| [`path_smoke_gemma4_lora.yaml`](path_smoke_gemma4_lora.yaml) | `sft` | Modal+Halo plumbing on Gemma 4 E2B. **Not** a Mistral submission. |
| [`sft_path_check.yaml`](sft_path_check.yaml) | `sft` | Ministral-3-3B-Base load + 10 steps. |
| [`distill_path_check.yaml`](distill_path_check.yaml) | `teacher-distill` | Stock 3B←8B path check. Path result only — does not update 1.6–1.9B estimates. |
| [`sft_path_check_minicpm.yaml`](sft_path_check_minicpm.yaml) | `sft` | MiniCPM5-1B (local-model stand-in student) load + 10 steps. Plumbing only. |
| [`distill_path_check_minicpm.yaml`](distill_path_check_minicpm.yaml) | `teacher-distill` | MiniCPM5-1B ← MiniCPM5-2B (shared tokenizer). Plumbing only. |
| [`templates/ministral3-ultrachat.jinja`](templates/ministral3-ultrachat.jinja) | — | Chat template for Base + UltraChat/Tulu messages. |
| [`templates/sft_base.yaml`](templates/sft_base.yaml) | `sft` | Method skeleton for `compose_config.py` (no model/dataset). |
| [`templates/distill_base.yaml`](templates/distill_base.yaml) | `teacher-distill` | Method skeleton for compose (no model/teacher/dataset). |
| [`templates/dpo_base.yaml`](templates/dpo_base.yaml) | `dpo` | LoRA preference skeleton; dataset is `datasets/out/synth/<domain>/dpo.jsonl`. |
| [`templates/grpo_offline_base.yaml`](templates/grpo_offline_base.yaml) | `grpo/offline` | LoRA offline GRPO; dataset is `datasets/out/synth/<domain>/grpo_offline.jsonl` (≥2 completions/group). |
| `generated/*.yaml` | varies | **Gitignored.** Written by [`scripts/compose_config.py`](../../../scripts/compose_config.py) from catalog domain + [`../models.yaml`](../models.yaml). |

Switch domain / student / teacher:

```bash
python scripts/compose_config.py list domains
python scripts/compose_config.py compose \
  --method sft --domain math --student ministral3-3b-base
python -m posttrain.synth.export --domain math
python scripts/compose_config.py compose \
  --method dpo --domain math --student ministral3-8b-instruct
python scripts/compose_config.py compose \
  --method grpo/offline --domain math --student ministral3-8b-instruct
python scripts/compose_config.py compose \
  --method teacher-distill --domain math --student ministral3-3b-base \
  --teacher ministral3-8b-base --data synth
# Workplace / CoworkerBench (held-out Harbor eval; train on synth only):
python -m posttrain.synth.generate tool_trace --domain general_worker --no-publish
python scripts/compose_config.py compose \
  --method sft --domain general_worker --student ministral3-8b-instruct --data synth
python scripts/compose_config.py compose \
  --method grpo/offline --domain general_worker --student ministral3-8b-instruct
# then --config generated/<stem>.yaml with launch_halo.py or Modal
# Modal helper: bash modal-commands.sh train --method teacher-distill \
#   --student ministral3-3b-base --teacher ministral3-8b-base --data synth
# CoworkerBench smoke (from posttrain/; needs Modal secret `openrouter` once):
# modal secret create openrouter OPENROUTER_API_KEY=<key>
# POSTTRAIN_TRACK=mistral uv run modal run modal/agent_eval_app.py::evaluate \
#   --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
#   --benchmarks coworker_bench --n-tasks 1 --label smoke
```

```bash
# Offline argv (no GPU)
python scripts/launch_halo.py \
  --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10 --dry-run

# Modal
modal run modal/halo_app.py::dry_run \
  --method sft --config path_smoke_gemma4_lora.yaml
modal run modal/halo_app.py::launch \
  --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10
```

Recipe-smoke (pruned student, full fine-tune) is a later config — not in this pass.
