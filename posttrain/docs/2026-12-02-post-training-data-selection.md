# Screening post-training data before a full run

**Date:** 2026-12-02  
**Status:** Proposed workflow; no experiment results recorded.

This note is the in-repo summary of the data-screening workflow for this competition tree.

Data utility can be estimated before full post-training, but a small training experiment is generally needed to establish whether a candidate improves the selected model. Utility depends on the checkpoint, target tasks, training method, and existing mixture.

## Suggested Halo experiment workflow

1. Choose the starting checkpoint and target capability. Define a development evaluation and reserve an untouched final test set.
2. Measure the starting model's failures to identify which skills the data should improve.
3. Screen candidate data for correctness, duplicates, evaluation overlap, coverage, and difficulty. Model inference can identify already-solved examples; high loss alone does not distinguish valuable challenges from bad labels.
4. Optionally estimate influence with a method such as [LESS](https://proceedings.mlr.press/v235/xia24c.html). Include warm-up, gradient collection, and selection costs in the budget.
5. Run matched pilots from the same checkpoint: existing mixture versus mixture with candidate data. Include random selection when evaluating a selection method. Match training tokens and record actual compute.
6. Evaluate target gains, regressions, and uncertainty. Use additional seeds where needed before committing to a larger run.
7. Scale the promising candidate and use the reserved final test only after selection is complete.

## Record for each candidate

| Field | Record |
| --- | --- |
| Target | Capability and intended evaluation metric |
| Starting point | Checkpoint revision and baseline scores |
| Data | Source/version, filtering, mixture weights, examples and tokens |
| Integrity | Correctness checks, deduplication, evaluation-overlap checks |
| Pilot | Training method, hyperparameters, seeds, token budget |
| Cost | Screening, selection, training, and evaluation compute |
| Outcome | Target-score change, retention metrics, uncertainty |
| Decision | Reject, investigate, or scale, with justification |

For preference training, verify preference labels. For RL, verify reward reliability and informative outcome variation. Proxy-model or LoRA pilot results are evidence, not guarantees of full-run performance.

This note proposes an experiment workflow; it does not establish competition eligibility or report completed training.
