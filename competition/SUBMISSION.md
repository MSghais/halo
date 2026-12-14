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

Halo LoRA SFT on Ministral 3 8B Instruct for French open-book insurance questions. The scored checkpoint is the public adapter MSGEncrypted/ministral3-8b-instruct-insurance.

## Result

On all 11 held-out Aurora insurance questions, seed 1234, accuracy moved from 0.6363636363636364 to 1.0. Citation faithfulness, refusal accuracy and abstention accuracy moved by the same amounts. Held-out loss at step 1000 moved from 2.7914185523986816 to 0.13835395872592926. One H100, Halo hopper-1.3.0, one eval seed. The job took 1327.33 seconds.

## How to reproduce

Training: `halo launch sft posttrain/tracks/mistral/configs/sft_insurance_ministral3_8b.yaml -n 1 -- --report_to=none`. Evaluation: `bash posttrain/modal-commands.sh experiment --track mistral --student ministral3-8b-instruct --domain insurance --steps 1000 --eval-spec tracks/mistral/evals/insurance-compare.yaml --tag ft-mistral-insurance`.

## What it builds on

The Aurora pack is original. 34 of its 61 published training rows were drafted with Codex. The published dataset is MSGEncrypted/halo-insurance-fr-synthetic.

## Limits

One eval seed and 11 questions. The recipe loads the public dataset MSGEncrypted/halo-insurance-fr-synthetic, the 61-row pack. A local copy of insurance_train.jsonl later grew to 1520 rows. A later adapter scored insurance_fr at base 0.0 on 456 rows under the strict scorer. This result is the 11-question comparison. Training used Halo hopper-1.3.0. lm-eval is not in the Halo image, so scoring runs through the workshop evaluator on Modal.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
