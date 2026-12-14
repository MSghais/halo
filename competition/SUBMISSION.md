# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, openrouter, nebius
- Team lead: @MSghais
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

Halo LoRA SFT of thinkingmachines/Inkling-2-Mini for 200 steps on the converted Heimdall cyber mix.
The scored tasks are defensive knowledge items and synthetic access, patch, recovery and paired decisions.
The recipe is `posttrain/tracks/inkling/configs/sft_cyber_inkling2_mini.yaml`.

## Result

CVE-to-CWE exact match, one eval seed, first 50 of 1000: 0.38 base, 0.58 trained.
Held-out loss at step 200: 1.2699064016342163 base, 0.8826010823249817 trained.
Scoped access accuracy on all 100 items: 0.86 base, 0.77 trained.
Recovery accuracy on all 100 items: 0.57 base, 0.45 trained.
The other task scores, including the flat ones and the drops, are in `result.points`.
One repeat. Training seed 42. Eval seed 1234. One H200.

## How to reproduce

```bash
halo launch sft posttrain/tracks/inkling/configs/sft_cyber_inkling2_mini.yaml -n 1 -- --report_to=none
```

Build the training file first with `python posttrain/datasets/convert.py --entry cyber_heimdall -n 0`.
The base-versus-trained scores come from:

```bash
bash posttrain/modal-commands.sh experiment --track inkling --student inkling2-mini --domain cyber --preset full --steps 200 --eval-spec tracks/inkling/evals/cyber-compare.yaml --tag ft-inkling-1seed
```

## What it builds on

Halo's `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`.
Training rows come from AlicanKiraz0/Cybersecurity-Dataset-Heimdall-v1.1 at revision c731f81fa7c263fc94515564a81b29652a885d28, after `posttrain/datasets/convert.py`. The converted file is https://huggingface.co/datasets/MSGEncrypted/cyber-heimdall-halo-sft/tree/13b45cf5f58430d59cbfc71e727af110627611f9.

## Limits

One eval seed. CTI-MCQ, CyberMetric and CVE-to-CWE are prefixes.
The checkpoint is https://huggingface.co/MSGEncrypted/inkling2-mini-cyber-sft-lora-full/tree/10bff91389b843d9a6a4a59ea6e10fb62a5da1b2.
Scoring uses the workshop evaluator on Modal, because lm-eval is not in the Halo image.
This commit is the hand-in. `final_review` is true.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
