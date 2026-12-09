# Configs

Qwen track YAMLs for `halo launch`. Paths inside them are checkout-relative and resolve from the repo
root (`/workspace` in a local Halo container and on Modal). Field sets follow Halo
`examples/sft/qwen3/` and `examples/distillation/qwen3_5/`.

| File | Method | Role |
| --- | --- | --- |
| [`templates/sft_base.yaml`](templates/sft_base.yaml) | `sft` | Method skeleton for `compose_config.py`: text-decoder LoRA r64, length 2,048, no packing |
| [`templates/distill_base.yaml`](templates/distill_base.yaml) | `teacher-distill` | Skeleton with the chunked distillation loss (248,320-token vocab) |
| [`templates/dpo_base.yaml`](templates/dpo_base.yaml) | `dpo` | LoRA preference skeleton; dataset is `datasets/out/synth/<domain>/dpo.jsonl` |
| [`templates/grpo_offline_base.yaml`](templates/grpo_offline_base.yaml) | `grpo/offline` | LoRA offline GRPO; dataset is `datasets/out/synth/<domain>/grpo_offline.jsonl` (≥2 completions/group) |
| `generated/*.yaml` | varies | **Gitignored.** Written by [`scripts/compose_config.py`](../../../scripts/compose_config.py) from the catalog and [`../models.yaml`](../models.yaml) |

```bash
python scripts/compose_config.py --track qwen list students
python scripts/compose_config.py --track qwen compose --method sft --domain math --student qwen3.5-9b
python scripts/compose_config.py --track qwen compose \
  --method teacher-distill --domain general --student qwen3.5-4b --teacher qwen3.5-9b
python -m posttrain.synth.export --domain math
python scripts/compose_config.py --track qwen compose --method dpo --domain math --student qwen3.5-9b
python scripts/compose_config.py --track qwen compose --method grpo/offline --domain math --student qwen3.5-9b
python scripts/compose_config.py --track qwen compose --method teacher-distill \
  --domain math --student qwen3.5-4b --teacher qwen3.5-9b --data synth
```
