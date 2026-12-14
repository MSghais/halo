# Inkling-2-Mini post-training for cybersecurity decisions

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, openrouter, nebius
- Team lead: @MSghais
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

The Inkling 2 Mini preview used Halo LoRA SFT. The evaluation covers held-out defensive decisions about access control, patch priority and recovery.

## Result

The saved limited comparison used an earlier task list. Evaluate the pinned export against the frozen task list before reporting a result.

## How to reproduce

The judge-facing evaluation command is pending a clean-checkout run on the pinned base model and checkpoint.

## What it builds on

Halo's `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`. Dataset sources
and other reused work remain to be confirmed.

## Limits

The held-out training loss in the preview was recorded before the final training step. It does not measure the exported checkpoint.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
