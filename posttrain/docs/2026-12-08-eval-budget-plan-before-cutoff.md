# What to evaluate before the cutoff, and what it costs

**Date:** 2026-12-08  
**Status:** Plan. Costs are the estimates of [2026-12-06-aa-eval-cost-gpu-vs-api.md](2026-12-06-aa-eval-cost-gpu-vs-api.md), not measurements. None of the AA eval code had run on Modal when this was written.

## Constraints

| Fact | Value | Source |
| --- | --- | --- |
| Submission cutoff | **Dec 10, 11:59 PM CET** (10:59 PM UTC) | [2026-12-02-how-to-submit.md](2026-12-02-how-to-submit.md), root `AGENTS.md` |
| Judging / winners | Dec 11–17 / Dec 18 | same |
| What the judges run | **our** eval: one command that scores a model, with numbers for the base and the trained model | root `AGENTS.md`, "Post-training tracks" |
| What else they check | fresh items, exact and near-duplicate overlap between training data and eval, a general regression check | same |
| What they score | result, usefulness, data and evals, writeup | [2026-12-02-how-to-submit.md](2026-12-02-how-to-submit.md#how-fine-tunes-are-judged) |

The judges do not score the Artificial Analysis benchmarks. Running the whole AA suite (about $140–190 per model, 4–8 h, mostly the agentic part) on several checkpoints would cost roughly $600–800 and is not needed for the submission.

## Tiers

| Tier | What | When | Cost per model |
| --- | --- | --- | --- |
| **0. Required** | The track domain's `primary` eval from [catalog.yaml](../datasets/catalog.yaml) (plain lm-eval, exact match) | base once, every checkpoint | ~$2–5 |
| **1. Regression guard** | GPQA Diamond (198), IFEval, `mmlu_pro --limit 20` (~280 items over 14 categories), AA-Omniscience (300; judge ~$0.2) | base once, every checkpoint | ~$5–10 |
| **2. Showcase** | HLE-Diamond (full, or `--limit 200`) and AA-Omniscience | base and final model only | ~$10–25 for both |
| **Skipped** | Terminal-Bench 4.1 and -Science, AutomationBench, AA-Briefcase-Lite, HLE text-only, full MMLU-Pro | — | saves ~$100+ per model |

Three or four checkpoints through tiers 0–1, plus tier 2 once, come to about **$60–80**. The agentic suite earns a run only on an agent or coding track, and then a single `--n-tasks 2` smoke (~$10) is the ceiling before the cutoff.

## The submitted eval command

- **Deterministic and fast.** The judges rerun it. Judge-graded tasks (HLE, Omniscience) need an API key the judges do not hold, and the agentic suite takes hours. The submitted command runs the domain's exact-match lm-eval tasks; judged and agentic scores go in the writeup as extra results.
- **Disjoint from training.** Every catalog eval entry is `train_policy: never`. Train on no benchmark data, including the public AA samples (Omniscience, Briefcase-Lite) and Terminal-Bench tasks, which ship their answer keys.
- **One seed for judged runs.** At temperature 0 repeated seeds regenerate the same answers; use `seeds: [1]` outside the required eval.

## Schedule

| Day | Work | Spend |
| --- | --- | --- |
| Dec 8 | pilot (`--limit` runs) and base model through tiers 0–1 | ~$15 |
| Dec 8–9 | train; tiers 0–1 on each checkpoint | ~$5–10 each |
| Dec 9 | tier 2 on base and final model; fill the base-vs-trained table | ~$10–25 |
| Dec 10 | writeup, model and dataset cards, push well before the cutoff | — |

Publishing the model, the dataset, the writeup and the push to the public fork are the participant's decisions.

## Commands

```bash
# Tier 0-1, base model (catalog roles exclude stretch by default)
POSTTRAIN_TRACK=mistral modal run modal/release_app.py::evaluate \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --tasks <domain primary tasks>,gpqa_diamond_cot_zeroshot,ifeval --label base-t01
POSTTRAIN_TRACK=mistral modal run modal/release_app.py::evaluate \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --tasks mmlu_pro --limit 20 --label base-mmlupro-l20
# Judged tasks need the Modal secret `llm-judge` (modal/README.md §7.1)
POSTTRAIN_TRACK=mistral modal run modal/release_app.py::evaluate \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --tasks aa_omniscience --label base-omni
# A checkpoint: --run-id <run_id> in place of --model
```

Run each judged task in its own call: `release_app.py` generates with transformers and has a 4 h timeout, which a long HLE run can reach.
