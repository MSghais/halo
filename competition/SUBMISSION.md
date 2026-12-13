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

Post-training workshop under `posttrain/` (shared catalog, eval tasks and launchers; Qwen
files under `posttrain/tracks/qwen/`): Halo LoRA SFT for `Qwen/Qwen4-35B-A3B` on the cyber
catalog mix. That cyber run is the intended scored checkpoint.

## Result

Not measured yet. Leave `result` empty in `competition/submission.yaml` until a before/after
eval on a frozen task.

## How to reproduce

```bash
bash posttrain/modal-commands.sh experiment --track qwen --student qwen4-35b-a3b --domain cyber --method sft --adapter lora --preset pilot
```

Eval / config: `posttrain/tracks/qwen/evals/cyber.yaml`. Replace `run.command` with a short judge-facing eval after the
measured run.

## What it builds on

Halo's `examples/sft/qwen4/qwen4-35b-a3b-1gpu-lora.yaml`.

## Limits

Draft publish fields only. Code, code-plus-cyber, and science are not submitted; code and
science have no Halo train file yet (`halo_ready: false`). No final_review.


## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
