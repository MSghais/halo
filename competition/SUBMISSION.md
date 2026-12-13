# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen4-35B-A3B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none yet
- Team lead: @MSghais
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

Post-training workshop under `posttrain/` (shared catalog, eval tasks and launchers; Qwen
files under `posttrain/tracks/qwen/`): Halo LoRA SFT for `Qwen/Qwen4-35B-A3B` on the cyber
catalog mix. That cyber run is the intended scored checkpoint. Code, code-plus-cyber, and
science runs stay experiments on this branch. Training runs through Halo (`halo launch` /
`torchrun`), not a separate trainer.
Measured results are not filled yet.

## Result

Not measured yet. Leave `result` empty in `competition/submission.yaml` until a before/after
eval on a frozen task.

## How to reproduce

```bash
# Filled when run.command is set after a measured eval.
```

## What it builds on

nothing

## Limits

Path checks and domain iteration only so far. No prune/quantize claim. No final_review.
Code, code-plus-cyber, and science are not submitted; code and science have no Halo train
file yet (`halo_ready: false`).

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
