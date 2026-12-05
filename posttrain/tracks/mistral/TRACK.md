# Mistral post-training — track pins

**Status (2026-12-05):** This checkout is the Halo Competition private copy
(`MSghais/halo-private`, branch `work`). Track id in the manifest: `ft-mistral`.
Primary student for first launches: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
(Halo `examples/sft/ministral3/*`).

| Gate | State |
| --- | --- |
| Competition checkout | yes — shared workshop `posttrain/`, Mistral files under `posttrain/tracks/mistral/` |
| Manifest track | `ft-mistral` (results / `final_review` still empty) |
| CPU data / config preflight | allowed |
| GPU path check | allowed when credits / GPUs are available; not a claim |
| Measured before/after | blocked until a task + eval are frozen in `POSTTRAINING.md` |

## Pins

| Field | Value | Source / date |
| --- | --- | --- |
| Halo image (Modal) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, set in [`track.yaml`](track.yaml) with the GPU (`H100`) | Halo 1.3.0 |
| Primary model | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | Halo Ministral 3 recipes |
| LoRA targets | language-model regex from `examples/sft/ministral3/*` | agent-docs/models/ministral3.md |
| Logging for judged / path runs | `report_to: none` | competition rerun rules |
| Pruned / distilled derivative | ask organisers before treating as track work | Discord / halo@whitecircle.ai |

## Local / Modal Halo

```text
# Checkout (preferred for path checks that must match the submission tree):
#   whitehalo shell --scratch <large-disk-dir> -- \
#     halo launch sft posttrain/tracks/mistral/configs/generated/<stem>.yaml -n 1 -- \
#       --max_steps=10 --report_to=none

# Modal (stock image + posttrain/ mounted at /workspace/posttrain; HALO_HF_PUSH=0 for path checks):
#   HALO_HF_PUSH=0 modal run posttrain/modal/halo_app.py::parse_config \
#     --method sft --config generated/<stem>.yaml
```

Record exact commands under `runs/` (gitignored) or the Modal volume `halo-competition-runs`.
