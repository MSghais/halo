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

Train a LoRA adapter for google/gemma-4-E2B-it with Halo SFT on a 128-row OpenR1-Math-220k split. The materialized train and validation files, provenance, recipe, evaluator, and paired per-example results are published.

## Result

On all 1,319 GSM8K test questions over seeds 1234, 2345, and 3456, the base scored 2,594/3,957 (65.55%) and the adapter scored 2,750/3,957 (69.50%). On a fixed 128-example BoolQ validation subset over the same seeds, the base scored 297/384 (77.34%) and the adapter scored 306/384 (79.69%). Greedy decoding; five GSM8K train demonstrations per seed; base and adapter revisions pinned. One paired H100 pass took 24.25 minutes.

## How to reproduce

Training: `HALO_HF_PUSH=0 POSTTRAIN_TRACK=gemma modal run posttrain/modal/halo_app.py::launch --method sft --config posttrain/tracks/gemma/configs/math_lora.yaml --max-steps 100 --report-to-none`. Evaluation: `python posttrain/tracks/gemma/evaluate_math.py --arm pair --seeds 1234 2345 3456 --batch-size 128 --output /tmp/gemma-math.json`. The full paired evaluator does not yet satisfy the repeated 30-minute clean-checkout rerun budget; `final_review` remains false.

## What it builds on

Base model: [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37). Training data: [released 128-row split and provenance](https://huggingface.co/datasets/MSGEncrypted/gemma4-e2b-it-math-dataset), sourced from [OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k). Adapter: [Gemma math LoRA](https://huggingface.co/MSGEncrypted/gemma4-e2b-it-math-sft-lora). Evaluation: pinned GSM8K test and BoolQ validation subset; see `posttrain/tracks/gemma/evaluate_math.py` and the JSON artifact listed in the manifest.

## Limits

The GSM8K measure requires a numeric final line, and the BoolQ subset measures one aspect of retention.

## Writeup and post

- Writeup: https://huggingface.co/spaces/MSGEncrypted/halo-post-training-writeup
- X post: https://x.com/MSG_Encrypted/status/2132217318566453589

## Acknowledgment

- Rules read and accepted by: @MSghais, 2026-12-05
