# Audit of the post-training workflow: eval, data, train, re-eval

**Date:** 2026-12-09  
**Status:** Audit only. No fixes and no GPU jobs. Read against `work` at `376f1175`, plus the uncommitted `synth/` changes (12 files, +708/−89). Earlier audits stay as written: [synth audit](2026-12-08-synth-audit.md), [submission methodology](2026-12-08-halo-submission-methodology.md), [eval budget plan](2026-12-08-eval-budget-plan-before-cutoff.md).

## Verdict

The individual pieces exist: a catalog with `train_policy`, decontamination, a synth pipeline with blind solving and pass@k, an lm-eval runner that logs samples, and an experiment runner that refuses mismatched baseline and trained settings. The **loop that joins them** is not there yet. The eval is not frozen, the only measured run uses an n=50 smoke eval that cannot separate signal from noise, the training data of that run skipped the decontamination step, and the workshop can only compose SFT and teacher distillation. With ~4 days left, freezing the eval comes before any training.

## 1. Deadline

Halo's `competition` branch moved the cutoff to **Dec 13, 11:59 PM PT (Dec 14, 07:59 UTC)**. The root `AGENTS.md` in this copy and the [eval budget plan](2026-12-08-eval-budget-plan-before-cutoff.md) still say Dec 10. The tip also changed `competition/submission.yaml` (5 lines), so diff the manifest against `git show FETCH_HEAD:competition/submission.yaml` before the final push.

## 2. The target workflow

```text
0 freeze eval → 1 baseline → 2 error analysis → 3 data (curate, synth, verify, decontaminate)
      ↑                                                        ↓
6 keep / drop  ←  5 re-run the same eval  ←  4 train one arm (SFT → DPO / OPD / GRPO)
```

Each arm changes one variable, runs through the same eval with the same settings, and is kept only if its gain on the target beats the minimum detectable effect without a regression elsewhere.

## 3. Stage-by-stage findings

| Stage | What exists | Gap | Severity |
| --- | --- | --- | --- |
| 0. Freeze eval | Freeze table in [POSTTRAINING.md](../tracks/mistral/POSTTRAINING.md); catalog `role: primary` entries | Every field still `_UNFROZEN_`. The only eval spec is [`math-smoke.yaml`](../tracks/mistral/evals/math-smoke.yaml): GSM8K, `limit: 50`, one seed | **Blocking** |
| 0. Regression guard | Tier 1 in the [eval budget plan](2026-12-08-eval-budget-plan-before-cutoff.md) (GPQA Diamond, IFEval, MMLU-Pro `--limit 20`) | No eval spec contains it, so `experiment_app.py` never runs it. Judges run a general regression check | High |
| 1. Baseline | `release_app.py::_evaluate`: lm-eval, `log_samples=True`, seeds pinned, sample fingerprints | Fine as a tool. Baseline cache key still omits GPU type (open since Dec 8) | Low |
| 2. Error analysis | Per-sample outputs written by lm-eval | No step reads them or groups failures, so method choice is a guess | Medium |
| 3. Data: catalog | `datasets/prepare.py` drops exact and 13-gram matches against benchmark items (`contamination.py`) | The Dec 5 run trained on `open-r1/OpenR1-Math-220k` **by Hub id**, not on a `prepare.py` output, so its rows never went through that filter | High |
| 3. Data: synth | Dec 8 finding A fixed (blind solve, hinted retry tagged, `teachers.py:161-210`); the gold rescue is gone (`teachers.py:244`); `sample_all` added (`template.py:216`, `grounded.py:270`); pass@k difficulty (`difficulty.py`); decontam per domain (`decontam.py`) | MATH-500 skipped in synth decontam (`decontam.py:40`), and MATH-500 is a primary candidate. Two contamination implementations (`datasets/contamination.py` coverage vs `synth/decontam.py` + `ngrams.py` Jaccard) can disagree on one row. 708 lines uncommitted, so the App has not recorded them | Medium |
| 4. Train | `compose_config.py` and `halo_app.py::parse_config` for `sft` and `teacher-distill` (`halo_app.py:317-333`); synth exports `dpo` and `grpo_offline` (`export.py:238`) | No compose or parse path for DPO/SMPO, offline GRPO or on-policy distillation, although Halo ships all three. The `dpo` / `grpo_offline` exports have not been regenerated since `sample_all` landed, so whether they now hold rows is unknown | High |
| 5. Re-eval and compare | `experiments.py::compare_evaluations` refuses mismatched settings, tasks, metrics and sample fingerprints | It reports per-seed and mean deltas only: no per-item paired test, no confidence interval. Repeats are eval seeds around one training run, not training repeats | Medium |
| 6. Decide and record | `state.json`, `provenance.json`, per-seed result files | The Dec 5 experiment has no `comparison` key (stage never run) and `source_dirty: true`, so it is not reproducible from its commit | Medium |

Re-checked from Dec 8: the Modal mounts now exclude `.env` and `.env.*` (`layout.py:23`). `release_app.py` still binds the `llm-judge` secret at import (`release_app.py:88`), and `halo_app.py` still pushes to the Hub by default (`halo_app.py:171`, `HALO_HF_PUSH=0` to skip). Neither was retested.

## 4. What the Dec 5 run shows

`mistral-20261205T223920Z-9885950b`: Ministral 3 8B Instruct, LoRA r64, 100 steps on OpenR1-Math, GSM8K 5-shot, n=50, seed 1234.

| Metric | Baseline | Trained | Δ | SE of Δ (unpaired) |
| --- | --- | --- | --- | --- |
| `exact_match,strict-match` | 0.46 | 0.80 | +0.34 | 0.091 |
| `exact_match,flexible-extract` | 0.74 | 0.86 | +0.12 | 0.080 |

Strict match tests the answer format; flexible extract tests the answer. Most of the jump is the model learning the 5-shot `#### N` format, not math. The flexible gain is 1.5 SE, inside the noise at n=50. Neither number is a result. They show that the pipeline runs end to end.

## 5. Sizing the eval

Minimum detectable effect ≈ 2 × √2 × √(p(1−p)/n), the conservative bound in [POSTTRAINING.md](../tracks/mistral/POSTTRAINING.md). A paired per-item test usually does better, because baseline and trained answers are correlated.

| n | MDE at p = 0.5 | MDE at p = 0.8 |
| --- | --- | --- |
| 50 | 20 pts | 16 pts |
| 200 | 10 pts | 8 pts |
| 500 (MATH-500) | 6.3 pts | 5.1 pts |
| 1319 (GSM8K test) | 3.9 pts | 3.1 pts |

The baseline already scores 0.74 flexible on GSM8K, so a math track needs the full 1319 items, or MATH-500 plus a harder set, to show a few points. The target eval needs n ≥ 500.

## 6. Recommended flow for the remaining days

| Day | Work |
| --- | --- |
| Dec 9–10 | Commit and push the `synth/` work. Freeze task, eval and regression suite in POSTTRAINING.md, with n ≥ 500. Write one eval spec with target and tier 1. Run the full baseline. Read 50–100 failures |
| Dec 10–11 | Build training data through `prepare.py` or synth (verified, decontaminated against the frozen eval including MATH-500, pass@k filtered to the 10–90% band, 10–30% general mix). SFT arm at 100 steps, then full budget |
| Dec 11–12 | One second-stage arm picked from the error analysis: DPO on on-policy pairs (sample the SFT model k times, verify, pair right vs wrong) or offline GRPO on the 10–90% prompts. Needs a compose path for that method first. Evaluate intermediate checkpoints |
| Dec 12–13 | Final matched comparison (`--rerun-baseline`, three eval seeds, clean tree). Reproduce command from a clean checkout. Cards, writeup, post, public fork, all on the participant's word |

Avoid online async GRPO with rollout servers this close to the cutoff: its setup cost is high and nothing in the workshop launches it.

## 7. Actions, in order

1. Commit and push `synth/` so the App records it.
2. Freeze the eval: fill POSTTRAINING.md and write `tracks/mistral/evals/<task>-final.yaml` with the target (no `limit`) and the tier 1 regression tasks.
3. Train from `datasets/out/` built by `prepare.py`, never from a raw Hub id, so the contamination filter applies.
4. Add MATH-500 to synth decontam (its Hub path is `HuggingFaceH4/MATH-500`), and point both decontamination paths at one implementation.
5. Add a per-item paired comparison (McNemar or a paired bootstrap over `log_samples` output) to `compare_evaluations`, with a confidence interval in the output.
6. Extend `compose_config.py` and `parse_config` to `dpo` and offline `grpo`. Regenerate the synth `dpo` / `grpo_offline` exports with `sample_all` and check their row counts.
7. Run `compare` on every finished experiment, from a clean tree.
