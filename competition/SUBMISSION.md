# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, openrouter, nebius
- Team lead: @MSghais
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

Post-training workshop under `posttrain/` (shared catalog, eval tasks and launchers; Mistral
files under `posttrain/tracks/mistral/`): catalog-driven Halo SFT configs for Ministral 3, with
paste-ready mixes for `general` and `math`, plus French regulated-document packs. Training runs through Halo (`halo launch` / `torchrun`), not a separate trainer.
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


## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
