# Combining knowledge from multiple LLMs

**Date:** 2026-12-02  
**Status:** Proposed research direction; no experiment results recorded.

This note is the in-repo summary of the multi-teacher direction for this competition tree.

There are four main options: multi-teacher distillation transfers capabilities into one student; weight merging combines compatible checkpoints; ensembling combines answers; routing chooses a specialist per request. Mixture-of-experts composition is a related architectural approach that needs compatibility work and often training.

## Candidate experiment

1. Select the target checkpoint and capabilities, such as coding and mathematics. Measure baseline performance and reserve an untouched final test set.
2. Select teachers based on measured strengths. Generate candidate answers on training prompts, excluding evaluation data.
3. Verify and deduplicate answers, then balance domain coverage. Teacher agreement alone is insufficient evidence of correctness.
4. Train matched single-teacher and multi-teacher students from the same starting checkpoint. Match training tokens and record teacher-generation and training costs.
5. Evaluate per-domain gains, regressions, and tasks requiring combined expertise. Compare deployment cost as well as accuracy.
6. If compatible fine-tunes from the same base exist, evaluate weight merging as a separate candidate. Do not assume unrelated checkpoints support naive averaging.

Suggested flow: **specialists → candidate answers → verification → balanced dataset → student → independent evaluation**.

This is a proposed workflow, not evidence that a combination improves performance or that any method is eligible for a particular competition track.

See also [Screening post-training data before a full run](2026-12-02-post-training-data-selection.md).
