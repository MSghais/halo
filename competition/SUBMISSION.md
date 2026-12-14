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

Halo LoRA SFT of Qwen/Qwen4-35B-A3B for 200 steps on the converted Heimdall cyber mix.
The scored tasks are defensive knowledge items and synthetic access, patch, recovery and paired decisions.
The recipe is `posttrain/tracks/qwen/configs/sft_cyber_qwen4_35b_a3b.yaml`.

## Result

Scoped access accuracy, one eval seed, full 100-item set: 0.87 base, 0.94 trained.
Held-out loss at step 200: 1.4140028953552246 base, 0.9196239709854126 trained.
CVE-to-CWE exact match on the first 50 of 1000: 0.56 base, 0.48 trained.
Paired-decision pair accuracy on all 160 items: 0.35 base, 0.3375 trained.
The other task scores, including the flat ones, are in `result.points`.
One repeat. Training seed 42. Eval seed 1234. One B200.

## How to reproduce

```bash
halo launch sft posttrain/tracks/qwen/configs/sft_cyber_qwen4_35b_a3b.yaml -n 1 -- --report_to=none
```

Build the training file first with `python posttrain/datasets/convert.py --entry cyber_heimdall -n 0`.
The base-versus-trained scores come from:

```bash
bash posttrain/modal-commands.sh experiment --track qwen --student qwen4-35b-a3b --domain cyber --preset full --steps 200 --eval-spec tracks/qwen/evals/cyber-compare.yaml --tag ft-hf-1seed
```

## What it builds on

Halo's `examples/sft/qwen4/qwen4-35b-a3b-1gpu-lora.yaml`.
Training rows come from AlicanKiraz0/Cybersecurity-Dataset-Heimdall-v1.1 at revision c731f81fa7c263fc94515564a81b29652a885d28, after `posttrain/datasets/convert.py`. The converted file is https://huggingface.co/datasets/MSGEncrypted/cyber-heimdall-halo-sft/tree/13b45cf5f58430d59cbfc71e727af110627611f9.

## Limits

One eval seed. CTI-MCQ, CyberMetric and CVE-to-CWE are prefixes.
The checkpoint is https://huggingface.co/MSGEncrypted/qwen4-35b-a3b-cyber-sft-lora-full/tree/cccc00e28770c6dc1863903c6eae8d562bbcf3ec.
Scoring uses the workshop evaluator on Modal, because lm-eval is not in the Halo image.
This commit is the hand-in. `final_review` is true.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
