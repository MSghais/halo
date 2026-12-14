# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @MSghais
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Train a Gemma 4 E2B math LoRA with Halo SFT on a selected OpenR1-Math-220k split.

## Result

A full paired evaluation of the pinned math checkpoint is running. The pilot is development evidence.

## How to reproduce

The paired evaluator is `posttrain/tracks/gemma/evaluate_math.py`. The public judge command awaits the final run and anonymous artifact access.

## What it builds on

Gemma 4 E2B Instruct and OpenR1-Math-220k. The evaluation uses GSM8K and BoolQ.

## Limits

The GSM8K measure requires a numeric final line, and the BoolQ subset measures one aspect of retention.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
