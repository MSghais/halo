# Gemma post-training — track pins

**Status (2026-12-11):** This checkout is the Halo Competition private copy
(`MSghais/halo-private`, branch `ft-gemma`). Track id in the manifest: `ft-gemma`.
Primary student: `google/gemma-4-E2B-it` (dense Gemma 4, ~5.1B bf16; path-smoked
LoRA on one H100 via `posttrain/tracks/mistral/configs/path_smoke_gemma4_lora.yaml`).

| Gate | State |
| --- | --- |
| Competition checkout | yes — shared workshop `posttrain/`, Gemma files under `posttrain/tracks/gemma/` |
| Manifest track | `ft-gemma` (results / `final_review` still empty) |
| CPU data / config preflight | allowed |
| GPU path check | allowed when credits / GPUs are available; not a claim |
| Measured before/after | blocked until a task + eval are frozen |

## Pins

| Field | Value | Source / date |
| --- | --- | --- |
| Halo image (Modal) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, set in [`track.yaml`](track.yaml) with the GPU (`H100`) | Halo 1.3.0; same image as the E2B smoke |
| Primary model | `google/gemma-4-E2B-it` | Dense Gemma 4; smallest full checkpoint already loaded here |
| Chat template | Hub stock (`chat_template: null`) | E2B/E4B never write the closed thought channel; do not pin `gemma4-chat.jinja` |
| Attention | `attn_implementation: eager` | On hopper-1.3.0, `sdpa` is applied to the E2B audio tower and `Gemma4AudioModel` rejects it at init |
| LoRA targets | `q_proj`…`down_proj` (bare names) | Same list as the E2B path smoke |
| Logging for judged / path runs | `report_to: none` | competition rerun rules |
| Later model | `google/gemma-4-26B-A4B-it` | Halo cookbook / `opt-gemma` MoE row; multi-GPU; not this branch's student |

## Local / Modal Halo

Pass `--track gemma` or set `POSTTRAIN_TRACK=gemma` (several tracks exist under `tracks/`).

```text
# Checkout (preferred for path checks that must match the submission tree):
#   whitehalo shell --scratch <large-disk-dir> -- \
#     halo launch sft posttrain/tracks/gemma/configs/generated/<stem>.yaml -n 1 -- \
#       --max_steps=10 --report_to=none

# Modal (stock image + posttrain/ mounted at /workspace/posttrain; HALO_HF_PUSH=0 for path checks):
#   POSTTRAIN_TRACK=gemma HALO_HF_PUSH=0 modal run posttrain/modal/halo_app.py::parse_config \
#     --method sft --config generated/<stem>.yaml
```

Record exact commands under `runs/` (gitignored) or the Modal volume `halo-competition-runs`.
