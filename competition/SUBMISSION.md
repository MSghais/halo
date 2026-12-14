# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, openrouter, nebius
- Team lead: @MSghais
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

The Nemotron 3.5 Lightning work uses Halo LoRA SFT. The finance smoke run and the later accounting pilot are separate experiments.

## Result

The public finance smoke export was scored on short accounting, economics and general QA slices. The later accounting pilot used a different checkpoint. Select the track objective and evaluate its matching checkpoint on held-out data.

## How to reproduce

The judge-facing evaluation command is pending a clean-checkout run on the pinned base model and checkpoint.

## What it builds on

Halo's `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml`.

## Limits

The finance smoke did not run the held-out finance-filings task. The accounting preview does not supply a finance result.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
