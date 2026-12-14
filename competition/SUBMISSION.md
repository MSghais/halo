# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen4-35B-A3B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, openrouter, nebius
- Team lead: @MSghais
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

The Qwen4-35B-A3B previews used Halo LoRA SFT. The entry evaluates defensive cybersecurity knowledge and decisions.

## Result

The saved comparisons used different revisions of the Qwen4 checkpoint and limited evaluations. A final revision, training mix and matched evaluation are pending.

## How to reproduce

The judge-facing evaluation command is pending a clean-checkout run on the pinned base model and checkpoint.

## What it builds on

Halo's `examples/sft/qwen4/qwen4-35b-a3b-1gpu-lora.yaml`.

## Limits

The previews ran on Blackwell. Record the GPU model and count from the final evaluation.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
