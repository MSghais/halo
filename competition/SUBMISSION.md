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

Provisional target is Nemotron 3.5 Lightning on the finance domain with Halo LoRA SFT via the
shared posttrain workshop (`posttrain/tracks/nemotron/`).

## Result

Not measured yet. Leave `result` empty in `competition/submission.yaml` until a before/after
eval on a frozen task.

## How to reproduce

```bash
bash posttrain/modal-commands.sh experiment --track nemotron --student nemotron-3.5-lightning --domain finance --method sft --adapter lora --preset pilot
```

Eval / config: `posttrain/tracks/nemotron/evals/finance-smoke.yaml`. Replace `run.command` with a short judge-facing eval after the
measured run.

## What it builds on

Halo's `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml`.

## Limits

Draft publish fields only. No measured comparison yet. No final_review.


## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
