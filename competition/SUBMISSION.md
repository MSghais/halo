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

The first experiment uses Halo LoRA supervised fine-tuning on cybersecurity
examples. The goal is to compare the base and adapted models on held-out
decisions about access control, patch priority and recovery.

## Result

No before-and-after scores are available yet. Leave `result` empty until a
measured eval on the frozen cyber task.

## How to reproduce

```bash
bash posttrain/modal-commands.sh experiment \
  --track inkling --student inkling2-mini \
  --domain cyber --method sft --adapter lora --preset pilot
```

Eval spec: `posttrain/tracks/inkling/evals/cyber.yaml`. Replace `run.command`
with a short judge-facing eval after the measured run.

## What it builds on

Halo's `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`. Dataset sources
and other reused work remain to be confirmed.

## Limits

Draft publish fields only. Accounting and finance are planned experiments. No
results are claimed. No final_review.


## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
