# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, openrouter, nebius
- Team lead: @MSghais
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Post-training workshop under `posttrain/` (shared catalog, eval tasks and launchers; Gemma
files under `posttrain/tracks/gemma/`): Halo LoRA SFT for Gemma 4 E2B (`google/gemma-4-E2B-it`)
on the cyber catalog mix. Training runs through Halo (`halo launch` / `torchrun`), not a
separate trainer.

## Result

Not measured yet. Leave `result` empty in `competition/submission.yaml` until a before/after
eval on a frozen task.

## How to reproduce

```bash
bash posttrain/modal-commands.sh experiment --track gemma --student gemma4-e2b-it --domain cyber --method sft --adapter lora --preset pilot
```

Eval / config: `posttrain/tracks/qwen/evals/cyber-compare.yaml`. Replace `run.command` with a short judge-facing eval after the
measured run.

## What it builds on

Halo Gemma 4 path-smoke and the shared posttrain workshop.

## Limits

Draft publish fields only. 26B-A4B is a later, larger model for this track, not this branch's student. No final_review.


## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
