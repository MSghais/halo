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

The saved Gemma 4 E2B preview used full supervised fine-tuning in Halo on synthetic cybersecurity examples. The evaluation covers defensive security knowledge and decisions.

## Result

The saved comparison was a limited full SFT preview with mixed results. A final checkpoint and matched evaluation are pending.

## How to reproduce

The judge-facing evaluation command is pending a clean-checkout run on the pinned base model and checkpoint.

## What it builds on

Halo Gemma 4 path-smoke and the shared posttrain workshop.

## Limits

The LoRA recipe and the full fine-tune are separate experiments. Only the recipe that produced the chosen checkpoint belongs in the final submission.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
