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

Post-train Ministral 3 8B Instruct with Halo LoRA SFT on a mix of French insurance, banking and administration examples.

## Result

The French regulated-document preview used a capped evaluation. Verify the strict scorer and rerun the pinned checkpoint on fresh held-out documents before claiming a result.

## How to reproduce

The judge-facing evaluation command is pending a clean-checkout run on the pinned base model and checkpoint.

## What it builds on

nothing

## Limits

The older insurance comparison includes a zero baseline under strict scoring. The preview adapter was trained on Halo 1.3.0. Judge reproduction on Halo 1.3.1 still needs verification.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
