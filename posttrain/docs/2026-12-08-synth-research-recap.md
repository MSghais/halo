# Synthetic data for post-training: research recap

**Date:** 2026-12-08
**Status:** Recap of current research, checked against `posttrain/synth/` as of commit `fb6f4b50`. Practices we already follow are in [best practices for synthetic data](2026-12-08-best-practices-synth-data.md); known bugs are in the [synth audit](2026-12-08-synth-audit.md); the earlier teacher survey is [synthetic data from teacher models](2026-12-03-synthetic-data-from-teacher-models.md).

## 1. What the research agrees on

### Pick the data, don't just make more of it

- Small, hard, checked sets beat large unfiltered ones for reasoning SFT. LIMO and s1 trained on about 1k picked traces. The OpenThoughts recipe work found that the choice of teacher and the filtering mattered more than volume.
- Filtering is the step that matters most. A smaller filtered set beats a bigger unfiltered one.

### Answer checking has replaced "looks fine" checks

- Use a program to check whenever you can: math with sympy, code by running tests, exact-match gold answers. Use an LLM judge from a different model family only where no program can check.
- Never show the teacher the gold answer. It will work backwards and invent reasoning to reach it (audit bug A, physics row 2).

### Synthetic data for RL means building environments, not answer pairs

This is the main direction in 2026. Each task is generated together with a checker that scores answers automatically.

| Work | What it generates |
|---|---|
| ReSyn (2602.20117) | Reasoning tasks, each paired with a checker. |
| EigenData / AReaL-SEA (2601.22607) | Multi-turn tool-use dialogues with a checker per task, trained on with GRPO. It fine-tunes the user simulator first to reduce reward noise. |
| COVERT (2604.09813) | Correct tool-use traces first, then adds decoy tools and noisy tool outputs. Rewards mostly by reference match, with a light judge for edge cases. |
| AutoGym (2609.22592) | Checks that a task can be solved and checked *before* generating it. |

### Difficulty is measured, not guessed

Run the student k times per prompt and keep the prompts it sometimes gets right. If every sample passes or every sample fails, GRPO gets no learning signal.

### Variety comes from structure

- Generate from a topic tree, personas and scenarios (Persona Hub, Tulu 3), not from a few fixed examples.
- Use several teachers. Data from different models reduces collapse compared with a single teacher.
- Remove near-duplicates by embedding similarity.

### Keep real data in the mix

- Synthetic data that *accumulates* alongside real data keeps test error bounded. Synthetic data that *replaces* real data makes it grow without limit (Gerstgrasser et al. 2024, building on Shumailov et al.'s model-collapse work).
- The real-data floors practitioners quote (10–30%) are rules of thumb, not established results. Test the ratio on our own runs.

### Contamination

- Paraphrasing a test question doesn't make it safe to train on (Yang et al. 2023).
- Decontaminate with n-gram overlap, then embedding similarity, then an LLM judge on borderline cases. Keep a held-back canary eval that nothing in the pipeline touches.

### Distillation is moving on-policy

The student generates its own answers and the teacher scores them token by token, instead of SFT on fixed teacher traces. It fixes errors that build up on outputs the student itself produces, and it costs less than RL.

## 2. Where our pipeline stands

| Practice | Status in `posttrain/synth/` |
|---|---|
| Generate from a taxonomy, with provenance on every row | ✅ Done |
| Cross-family judge, label checks | ✅ Done |
| Licence allowlist, web seeds | ✅ Done (`webseeds.py`, `websearch/licensing.yaml`) |
| Claim verification against sources | ✅ Started (`claims.py`) |
| Teacher solves without seeing the gold | ⚠️ Audit bug A; confirm the fix |
| Student pass@k difficulty | ❌ Still a guess from text length (`meta.py`) |
| Decontamination against `hub/benchmarks.yaml` | ❌ Missing; the biggest risk to competition scores |
| k samples per prompt (GRPO groups, DPO pairs) | ❌ Groups have one sample, so the RL exports are empty (audit bug E) |
| Tasks with checkers for RL | ❌ The `tool_trace` type is declared but nothing produces it |
| Real/synthetic ratio tested on a training run | ❌ No held-out synth eval yet |

## 3. What to do next, in order

1. **Decontamination plus pass@k filtering.** This protects the eval scores and gives GRPO a learning signal.
2. **`--sample-all`**, which always draws k samples. It fills the GRPO and DPO exports.
3. **Decide which metric judges a change.** Without one there's no way to tell whether a change helped. Recommended: a small SFT run scored on a held-out eval, rather than the judge's pass rate. This also settles the open question in the [synth agent overview](2026-12-08-synth-agent-overview.md).
4. **Physics and math as RL tasks** checked by sympy or numeric tolerance. This is the cheapest version of the "tasks with checkers" pattern.
5. **`tool_trace` tasks with checkers**, following COVERT and AutoGym. Only worth it if an eval in `hub/agentic/` rewards that behaviour (see [web search for synthetic data](2026-12-08-websearch-for-synth-data.md), item 8).

## Sources

- [ReSyn (2602.20117)](https://paperswithcode.co/paper/2602.20117)
- [EigenData / AReaL-SEA (2601.22607)](https://arxiv.org/abs/2601.22607)
- [COVERT (2604.09813)](https://arxiv.org/abs/2604.09813)
- [AutoGym (2609.22592)](https://arxiv.org/pdf/2609.22592)
- [A Survey on Post-training of LLMs (2503.06072)](https://arxiv.org/pdf/2503.06072)
- [Reverse-bottleneck theory of synthetic data in post-training (2410.01720)](https://arxiv.org/pdf/2410.01720)
- [Synthetic data in pre-training: scaling laws, benefits and pitfalls (2510.01631)](https://arxiv.org/pdf/2510.01631)

The 2026 practitioner guides that come up in searches are mostly vendor or blog content with inconsistent numbers, so they are not cited here.
