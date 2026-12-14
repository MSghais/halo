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

Halo LoRA SFT on Nemotron 3.5 Lightning, trained on a draw of 3200 finance, accounting and French-administration rows. The scored checkpoint is the public adapter MSGEncrypted/nemotron-3.5-lightning-back_office-sft-lora-pilot.

## Result

On the first 200 of 400 finance-filings questions, seed 1234, accuracy moved from 0.105 to 0.205. Yes/no accuracy moved from 0.5161290322580645 to 0.8064516129032258. Held-out loss at step 100 moved from 1.2250397205352783 to 0.7616686820983887. French boolqa fell from 0.9269662921348315 to 0.898876404494382, ARC challenge from 0.5731394354148845 to 0.544054747647562, and HellaSwag from 0.5672520882415935 to 0.550760334118655. Admin-fr accuracy on the first 50 of 456 stayed at 0.0. One H200, Halo hopper-1.3.1, one eval seed. The job took 1117.86 seconds.

## How to reproduce

`bash posttrain/modal-commands.sh experiment --track nemotron --student nemotron-3.5-lightning --domain back_office --steps 100 --train-limit 3200 --heldout-limit 64 --eval-spec tracks/nemotron/evals/back_office-compare.yaml --tag ft-nemotron-back-office`

The Halo launch line is `halo launch sft posttrain/tracks/nemotron/configs/sft_back_office_lora.yaml -n 1 -- --report_to=none`. The recipe loads MSGEncrypted/nemotron-back-office-sft, configs finance_document_grounded, accounting and admin.

## What it builds on

nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1 and Josephgflowers/Finance-Instruct-500k. The published mix is MSGEncrypted/nemotron-back-office-sft.

## Limits

One eval seed. Finance filings are a 200-row prefix of 400, and admin-fr is a 50-row prefix of 456. The other admin-fr metrics were 0.0 on both sides. A separate accounting pilot scored professional accounting at 0.625 base and 0.595 trained on the first 200 of 282. A separate finance smoke scored four 5-item slices at 0.8 on both sides. lm-eval is not in the Halo image, so scoring runs through the workshop evaluator on Modal.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
