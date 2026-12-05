# Qwen post-training track (`ft-hf`)

Post-train a Qwen model with Halo so it gets measurably better at one task. Pins and open questions:
[`TRACK.md`](TRACK.md).

**Status:** scaffold. No recipe run. No claim.

## Estimand and freeze (owner)

Same rule as the Mistral track ([`../mistral/POSTTRAINING.md`](../mistral/POSTTRAINING.md#estimand-and-freeze-owner)):
the owner freezes task and eval, computes SE and the paired-delta SD, and stops if the minimum detectable
effect is out of reach. Train and eval rows come from [`datasets/catalog.yaml`](../../datasets/catalog.yaml);
never train on `train_policy: never`.

| Field | Frozen value |
| --- | --- |
| Task | _UNFROZEN_ |
| Eval set | _UNFROZEN_ |
| n | _UNFROZEN_ |
| Baseline accuracy p | _UNFROZEN_ |
| SE = √(p(1−p)/n) | _UNFROZEN — owner computes_ |
| Paired-delta SD ≈ √2 · SE | _UNFROZEN — owner computes_ |
| Expected effect and ≥ 2× SD check | _UNFROZEN — owner_ |
| Chat render (Hub thinking / pinned template) | _UNFROZEN_ |
| Primary metric | _UNFROZEN_ |
| Stop rule | _UNFROZEN_ |

## Checklist

1. 10-step SFT path check of `qwen3.5-9b` on one H100; record peak memory, tok/s and Halo version under `runs/`.
2. Settle the chat render (TRACK.md) and re-compose.
3. Baseline eval of the untouched model on the frozen set.
4. Recipe run; merge the adapter; eval; paired comparison.
5. Optional: `teacher-distill` `qwen3.5-4b` ← `qwen3.5-9b` (path result first).
