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

The Mistral recipes in `posttrain/tracks/mistral/` use the shared dataset catalog to prepare
domain mixes for Halo SFT. The draft publish path is fr_regulated LoRA SFT on Ministral 3 8B Instruct.

## Result

Not measured yet. Leave `result` empty in `competition/submission.yaml` until a before/after
eval on a frozen task.

## How to reproduce

```bash
bash posttrain/modal-commands.sh experiment --track mistral --student ministral3-8b-instruct --domain fr_regulated --method sft --adapter lora --preset pilot
```

Eval / config: `posttrain/tracks/mistral/evals/fr_regulated-smoke.yaml`. Replace `run.command` with a short judge-facing eval after the
measured run.

## What it builds on

nothing

## Limits

Draft publish fields only. No prune/quantize claim. No final_review.


## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
