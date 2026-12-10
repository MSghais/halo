# Halo post-training methods, OPD, RLVR, and what `posttrain/` can run

**Date:** 2026-12-10
**Status:** Read from `agent-docs/`, code search and the `v1.3.0` tag file list. Nothing was run.
Checkout: `pyproject.toml` 1.3.1, past `v1.3.0`. The Mistral track pins `halo:hopper-1.3.0`.

## Methods

The training scripts below all exist at the `v1.3.0` tag. Their options may differ between the
tag and this checkout.

| Method | Script (`scripts/training/`) | Data columns |
| --- | --- | --- |
| SFT (also pre-training and MTP heads) | `sft.py` | `prompt` (message list) |
| DPO | `preference/dpo.py` | `prompt`, `chosen`, `rejected` |
| KTO | `preference/kto.py` | `prompt`, `completion`, `label` |
| SMPO (no reference model) | `preference/smpo.py` | `prompt`, `chosen`, `rejected` |
| Offline GRPO | `grpo/offline.py` | `prompt`, `completions`, `rewards` |
| Online GRPO (RLVR), online SDPG | `grpo/online.py` | `prompt`, `answer` |
| Async GRPO with environments | `grpo/environmental.py` | `prompt` (`answer` if graded) |
| Teacher distillation | `distillation/teacher_distill.py` | conversations |
| Self-distillation | `distillation/self_distill.py` | conversations |
| Reward modeling | `reward/reward_model.py` | `chosen`, `rejected` |
| Classification | `classification.py` | text, `label` |
| Embedding | `embedding.py` | pairs or triplets |

Source: [`agent-docs/training-methods/README.md`](../../agent-docs/training-methods/README.md).

## Distillation and OPD

- Each run trains one student. Teacher distillation takes one frozen `teacher_model`. No
  multi-student or multi-teacher option was found.
- Teacher distillation scores fixed dataset completions, so it is off-policy.
- OPD (on-policy distillation loss) exists in self-distillation and online SDPG. In both, the
  teacher is the policy itself, run with a hint that reveals the gold answer.
- No mode was found where the student samples and a separate, larger teacher scores the samples.

## RLVR + OPD (online SDPG)

Loss: `L = L_GRPO + beta(k)·L_OPD`
([`online-sdpg.md`](../../agent-docs/training-methods/distillation/online-sdpg.md)).

- Enable with `use_sdpg: true`. Start from `examples/grpo/online/rlvr-online-grpo-template.yaml`,
  where the block is commented out. `sdpg_beta_base: 0` is plain RLVR.
- vLLM only. CP, PP and `packed_microbatch_tokens` are refused. The OPD term is text-only.

## What `posttrain/` can run

`modal/halo_app.py` wraps `halo launch`. Its `::parse_config` handles only `sft` and
`teacher-distill`. RLVR and online SDPG are not set up here. They need:

1. A `halo:vllm-0.32.0` rollout server beside the trainer, reachable for NCCL weight sync
   ([`rollout-servers.md`](../../agent-docs/infrastructure/rollout-servers.md)).
2. A Modal app (or local compose setup) that runs both.
3. An online GRPO recipe under `tracks/mistral/configs/`.
4. Online GRPO argument classes in `_halo_parser_dataclasses`.
5. A check that vLLM serves the Ministral 3 family. Not checked yet.

A first plumbing test can use a small Qwen3 recipe from `examples/grpo/online/qwen3` with
`docker-compose.vllm.yml`.

To list the methods inside the pinned image, from `posttrain/`:

```bash
uv run modal run modal/halo_app.py::list_methods
```
