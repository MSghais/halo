# Qwen post-training — track pins

**Status (2026-12-05):** scaffold. Configs compose, `HaloArgumentParser` on the Halo 1.3.0 image accepts
them (Modal `::parse_config`, CPU) and `validate.py --fixtures-only` passes on the Qwen3.5 tokenizer.
No GPU step has run. No claim.

Qwen has no partner track, so the work enters the HuggingFace track `ft-hf`. The judges compare it with
other `ft-hf` submissions on the same model and GPU type.

| Gate | State |
| --- | --- |
| Track folder | `posttrain/tracks/qwen/` (shared workshop; select with `--track qwen` / `POSTTRAIN_TRACK=qwen`) |
| Manifest | its own submission branch with `track: "ft-hf"` and `extra.model` set; `work` keeps `ft-mistral` |
| CPU data / config preflight | done for `qwen3.5-9b__general__sft` |
| GPU path check | not run |
| Measured before/after | blocked until a task + eval are frozen in `POSTTRAINING.md` |

## Pins

| Field | Value | Source |
| --- | --- | --- |
| Halo image (Modal) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, GPU `H100`, in [`track.yaml`](track.yaml) | Halo 1.3.0 |
| Primary model | `Qwen/Qwen3.5-9B` (`Qwen3_5ForConditionalGeneration`, 32 layers, vocab 248,320, untied) | Hub `config.json` |
| Distill pair | student `Qwen/Qwen3.5-4B` ← teacher `Qwen/Qwen3.5-9B` (same vocab) | Hub `config.json` |
| Fallback | `Qwen/Qwen3-4B-Instruct-2507` (plain `Qwen3ForCausalLM`, non-thinking) | Halo `examples/sft/qwen3/` |
| LoRA targets | text decoder: `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`, `mlp.{gate,up,down}_proj`; vision tower untouched | transformers 5.24 `modeling_qwen3_5.py` |
| Chat template | the Hub's (`chat_template: null`), `assistant_message_template: "<\|im_start\|>assistant\n"` | Halo Qwen recipes |
| Logging for judged / path runs | `report_to: none` | competition rerun rules |

## Open questions before a recipe run

- **Thinking render.** Qwen3.5's Hub template thinks by default, and with `preserve_thinking` every
  assistant turn renders a `<think>` block, empty when the row carries no reasoning. Training on that
  teaches empty reasoning. Decide per task: keep the Hub render (and serve with it), or pin a Halo
  template from `jinja-templates/qwen3/` (agent-docs/models/qwen3_5.md, "Chat templates"). Train and
  serve under one render.
- **Hopper backward.** On H100/H200 Halo replaces fla's broken gated-delta backward kernel with a torch
  version, which is slower. Measure step time on the first path check.
- **Export.** The LoRA trains on the composite's text tower; merge with
  `scripts/after_training/merge_peft_adapters.py` and check the merged model loads before an eval.

## Commands

```bash
# from posttrain/
python scripts/compose_config.py --track qwen compose --method sft --domain general --student qwen3.5-9b
uv run --all-groups python datasets/validate.py --track qwen --config generated/qwen3.5-9b__general__sft.yaml --fixtures-only -n 100
# from the repo root
POSTTRAIN_TRACK=qwen HALO_HF_PUSH=0 modal run posttrain/modal/halo_app.py::parse_config \
  --method sft --config generated/qwen3.5-9b__general__sft.yaml
POSTTRAIN_TRACK=qwen HALO_HF_PUSH=0 modal run posttrain/modal/halo_app.py::launch \
  --method sft --config generated/qwen3.5-9b__general__sft.yaml --max-steps 10
```
