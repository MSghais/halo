# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none yet
- Team lead: @MSghais
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Post-training workshop under `posttrain/` (shared catalog, eval tasks and launchers; Gemma
files under `posttrain/tracks/gemma/`): Halo LoRA SFT for Gemma 4 E2B (`google/gemma-4-E2B-it`),
the smallest full Gemma 4 checkpoint already path-smoked on one H100. Training runs through
Halo (`halo launch` / `torchrun`), not a separate trainer.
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
26B-A4B is a later, larger model for this track, not this branch's student.

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
