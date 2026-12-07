# Post-training 2026: research, production practice, and Halo 1.3.0 coverage

**Date:** 2026-12-05  
**Status:** Literature map; no experiment results recorded. Track: `ft-mistral`
([`tracks/mistral/POSTTRAINING.md`](../tracks/mistral/POSTTRAINING.md)).

**Verification level, read first.** This note comes from web-search snippets and abstracts
collected on 2026-12-05, plus background knowledge. **No PDF was opened.** Every number below
is *the paper's claim*, mostly from single-lab preprints with no stated seeds. Treat them as
priors for what to try, not as effect sizes for sizing a run. The tag ⚠ marks a claim that came
only from a secondary source. §10 was checked against this checkout's `agent-docs/` (docs and
grep, no run).

Related: [data screening](2026-12-02-post-training-data-selection.md) ·
[synthetic data from teachers](2026-12-03-synthetic-data-from-teacher-models.md) ·
[combining knowledge from multiple LLMs](2026-12-02-combining-knowledge-from-multiple-llms.md).

---

## 0. TL;DR — the 2026 consensus pipeline

```text
(mid-training) → SFT (format + reasoning traces) → [DPO-family, optional] → RLVR (GRPO-family)
                                                 ↘ on-policy distillation (if a teacher exists)
```

1. **SFT teaches format. RL and on-policy distillation teach the policy.** Recent open recipes
   put most of their effort into large-scale RLVR and use SFT to set it up
   ([Interconnects review](https://www.interconnects.ai/p/frontier-post-training-recipe-review)).
2. **Start from vanilla GRPO from a published recipe.** Add a variant only when a named failure
   mode shows up (§2).
3. **When a stronger teacher exists, on-policy distillation is cheaper than RL** and is used in
   the Qwen3, MiMo and GLM-5 pipelines (§3). **This is the most relevant section for Halo.**
4. **LoRA is enough for RL**, down to rank 1 (§4). It is not enough for SFT on a lot of data.
5. **Most RL "instability" is systems bugs**: train/inference logprob mismatch, precision,
   stale weights. Fix the plumbing before you tune the loss (§5).

---

## 1. Reference recipes worth copying

| Recipe | What it is | Steal |
| --- | --- | --- |
| **Tülu 3** (AI2) — [tech](https://allenai.org/blog/tulu-3-technical), [405B](https://allenai.org/blog/tulu-3-405b) | Canonical open SFT → DPO → RLVR | Data mix, decontamination, the RLVR name |
| **Olmo 3 / OlmoRL** — [arXiv:2512.13961](https://arxiv.org/pdf/2512.13961), [blog](https://allenai.org/blog/olmo3) | GRPO plus about six fixes | Zero-gradient filtering, **active sampling**, token-level loss, TIS, clip-higher, no KL, no std-norm ⚠. Offline difficulty filter: 8 samples, drop prompts with ≥ 6/8 correct ([blog ⚠](https://learnycurve.substack.com/p/training-olmo-3-to-think-and-code)). 15 → 6 days of training from async + in-flight weight updates ⚠ |
| **ScaleRL** — [arXiv:2510.13786](https://arxiv.org/pdf/2510.13786), ICLR 2026 oral | 400k GPU-h study of RL scaling | Fit a **sigmoid of reward vs compute** to early runs to predict the ceiling. Recipe: PipelineRL async, forced length interruption, **CISPO** loss, prompt-level loss averaging, batch-level advantage norm, **FP32 logits** |
| **Rufus-Air** — [arXiv:2609.29421](https://arxiv.org/html/2609.29421v1) (~Sep 2026) | Fully open pipeline on GLM-4.5-Air-Base | Stage order: SFT → reasoning RL → code RL → IF RL → agent RL (general / code / search) → RLHF |
| **Open midtraining for agentic post-training** — [arXiv:2610.22019](https://arxiv.org/pdf/2610.22019) | Midtraining before post-training, Nemotron | Short fixed SFT runs as an **eval protocol for base-model quality**. 14 verifiable RLVR environments |
| **QED-Nano** — [arXiv:2604.04898](https://arxiv.org/pdf/2604.04898) | Tiny model trained to prove theorems | Small-model RL recipe, the closest size class to a ~1B Halo student |

---

## 2. GRPO family — what each variant actually changes

**The useful lens** ([arXiv:2607.00152](https://huggingface.co/papers/2607.00152), single preprint, unverified).
With binary rewards, a group of G samples with k correct has reward std σ = √(k(G−k))/G.

| Method | What it does with σ | Practical meaning |
| --- | --- | --- |
| GRPO | divides the advantage by σ | upweights near-unanimous groups (easy or hard prompts) |
| Dr. GRPO | drops the ÷σ (and the per-response length norm) | removes difficulty bias and length bias |
| DAPO | discards groups with σ = 0 (dynamic sampling) | no wasted batch slots on all-right / all-wrong groups |

Repo tie-in: σ = √(k(G−k))/G is the **same √(p(1−p))** as the SE of a proportion in
`POSTTRAINING.md`. A group at p = 0.5 carries the most signal for the same reason a p = 0.5
eval has the widest CI.

**DAPO's other knobs** ([DAPO paper](https://arxiv.org/abs/2503.14476)): clip-higher (decoupled
ε_low / ε_high, which fights entropy collapse), **token-level** loss averaging (long correct
answers are not diluted), overlong reward shaping, **no KL term**.

**CISPO** (MiniMax, adopted by ScaleRL): clip and stop-gradient the *importance weight* instead of
clipping the token update, so rare high-information tokens still get gradient. ScaleRL reports
that the loss choice (CISPO over DAPO/GRPO) and FP32 logits **raise the asymptote**. Off-policy
lag and curriculum change only **efficiency** (ICLR slides). The FP32 effect A: 0.52 → 0.61 comes
from a wiki ⚠.

**A minimal counter-claim** (survey [arXiv:2407.16216](https://arxiv.org/pdf/2407.16216) ⚠):
a two-technique recipe on a vanilla PPO loss reportedly beats technique-heavy DAPO. Read it as:
**most variants are fixes for specific pathologies, not universal improvements.**

**Predicting runs** ([Predictable GRPO, arXiv:2606.30789](https://arxiv.org/pdf/2606.30789), Unsloth/Nutanix).
Training reward behaves like a damped oscillator: momentum is the inertia, off-policy lag
erodes the damping, and **group size acts mostly as noise temperature**, so the mean
trajectory is roughly invariant to G. The paper reports R² ≥ 0.91 across 3 models. For a
hackathon: G is a variance knob, not a quality knob. Don't spend GPU time sweeping it.

### Failure-mode → fix table (the production checklist)

| Symptom in logs | Likely cause | Fix |
| --- | --- | --- |
| Many groups with reward std = 0 | prompts too easy or too hard | offline difficulty filter (keep 0 < pass-rate < ~0.75) plus active / dynamic sampling |
| Entropy collapses early, pass@k drops | over-sharpening | clip-higher, a little entropy bonus, stop earlier |
| Response length runs away | length bias, overlong truncation | Dr. GRPO normalization, overlong shaping, max-len interruption |
| Reward climbs, eval flat or down | reward hacking or format exploit | inspect samples, harden the verifier, gold-judge spot checks (§6) |
| Sudden collapse mid-run | train/infer mismatch (§5) | TIS/MIS, FP16, check weight sync |
| Smooth reward, noisy eval | eval n too small | that is the noise floor, not the model. See §8 |

---

## 3. On-policy distillation (OPD) — top priority for Halo

**Idea.** The student samples its own completions. The teacher scores every token. The loss is
per-token **reverse KL** (student ‖ teacher) on *student* samples. This gives dense, RL-like
on-policy supervision without a verifier, and it avoids the train/test exposure bias of
off-policy SFT on teacher outputs. (Thinking Machines blog, Oct 2025, plus the Qwen3 report.)

**2026 evidence (all preprints):**

- Adopted in the **Qwen3, MiMo and GLM-5** pipelines with "substantial gains". The same analysis
  calls OPD *"poorly understood and fragile"* ([arXiv:2604.00626](https://arxiv.org/abs/2604.00626)).
- **Small models are the hard case.** Reopold ([arXiv:2603.25562](https://arxiv.org/abs/2603.25562))
  treats the teacher/student log-ratio as a reward and adds RL-style stabilization because plain
  OPD fails to replicate on small LMs.
- Trust-Region OPD for small reasoning models ([arXiv:2606.01249](https://arxiv.org/html/2606.01249)).
- Self-distillation: **4–8× token efficiency vs GRPO** claimed ([arXiv:2601.18734](https://www.arxiv.org/pdf/2601.18734)).
- Variants: On-Policy Delta Distillation ([2607.15161](https://huggingface.co/papers/2607.15161.md)),
  sparse probing + outcome calibration, which fixes reverse-KL mode-dropping
  ([2608.04419](https://huggingface.co/papers/2608.04419.md)).
- Survey (Tencent, Apr 2026): [arXiv:2604.13016](https://arxiv.org/pdf/2604.13016v1).

**Correction, 2026-12-05 (checked against `agent-docs/training-methods/distillation/`).**
Halo 1.3.0's `teacher-distill` takes `distill_loss: kl_divergence | reverse_kl | jensen_shannon | …`,
plus `distill_topk`. All of these stay **off-policy** (per-token, on dataset prefixes). Halo's
docs say so explicitly. True on-policy distillation in Halo is **online SDPG** (`grpo/online.py
--use_sdpg`, `L_GRPO + β·L_OPD`). Its teacher is the student given a hint, not a separate model,
the modality is text only, and it is untested on `mistral3`. The paragraph below predates this
check, and its conclusion still holds.

**Halo implication (check against the artifact, not this note).** The repo index records that
Halo's `teacher-distill` uses **forward KL**
(the earlier Mistral design notes). Forward KL on
teacher or fixed data is **off-policy** distillation: mode-covering, with exposure bias. If Halo
cannot sample from the student inside the loss loop, you are *not* doing OPD, and the 2026 OPD
results do not transfer to your run. **Verify in Halo's source before citing any OPD number in
the write-up.** Practical ordering for a pruned student: forward-KL distill first (cheap,
recovers the pruned capacity), then a short OPD or RL phase if the plumbing allows it.

---

## 4. LoRA in post-training

- **RL: rank 1 ≈ full FT.** Thinking Machines, *LoRA Without Regret*
  ([TRL docs](https://huggingface.co/docs/trl/main/en/lora_without_regret)). Policy gradient
  extracts about **1 bit per episode**, so capacity is not the bottleneck. Use roughly **10× the
  full-FT learning rate** and apply LoRA to **all layers, MLP included**, not attention only.
- **Below rank 1.** TinyLoRA ([arXiv:2602.04118](https://arxiv.org/abs/2602.04118), Meta FAIR)
  reports within 5% of full FT on GSM8K with GRPO on Qwen2.5-7B-Instruct.
- **Counterpoint** ([arXiv:2511.08567](https://www.arxiv.org/pdf/2511.08567)): rank 1 matches,
  but PiSSA-style variants add nothing, and the **LR scaling needed to close the gap often
  destabilizes training**. Sweep a small number of LRs, not ranks.
- **SFT is different.** With large datasets LoRA under-fits relative to full FT ("learns less,
  forgets less", [arXiv:2405.09673](https://arxiv.org/pdf/2405.09673)).
- Halo implication: `POSTTRAINING.md` plans the recipe smoke as **full fine-tune** of a pruned
  student. That is right for *capacity recovery after pruning*, which is SFT-like and data-heavy.
  LoRA is fine for any RL phase after it.

---

## 5. Systems: the train/inference mismatch (production's #1 silent bug)

The rollout engine (vLLM/SGLang) and the trainer (FSDP/Megatron) compute **different logprobs
for the same tokens** because of kernels, precision and batch-dependent numerics. The policy
gradient is then silently off-policy, and runs can collapse.

- **BF16 is the main culprit.** The mismatch grows with response length. **FP16** keeps it about
  24× smaller ([arXiv:2510.26788](https://arxiv.org/html/2510.26788)).
- **TIS** (truncated importance sampling: cap the π_train/π_infer ratio, typically at 2.0) and
  **MIS** (mask tokens whose ratio exceeds the cap) stabilize training, including with 8-bit and
  FP8 rollouts ([NeurIPS 2025](https://neurips.cc/virtual/2025/126728),
  [arXiv:2601.18150](https://www.arxiv.org/pdf/2601.18150)).
- The mismatch **alone** can trigger collapse ([arXiv:2605.14220](https://arxiv.org/html/2605.14220)).
- **Log this every step**: mean and max |logp_train − logp_infer| per token. If it drifts, fix it
  before touching the loss.
- Async RL (PipelineRL, prime-rl, in-flight weight updates) is now standard for throughput. It
  adds a bounded staleness that TIS/CISPO also absorbs.

---

## 6. Rewards beyond verifiers

- **Rubrics as Rewards** (Scale AI, [arXiv:2507.17746](https://arxiv.org/html/2507.17746v2), ICLR 2026):
  checklist rubrics graded by an LLM judge as the GRPO reward. Reports up to +31% relative on
  HealthBench over Likert judges, and lets *smaller* judges work.
- **Rubric rewards get hacked.** The gap between proxy and gold judge widens from 29% to 44% on
  HealthBench-Hard. **Rubric Dropout** is a one-line fix with no extra judge calls
  ([arXiv:2608.11669](https://arxiv.org/pdf/2608.11669)).
- **Binary self-proposed criteria** beat holistic judge scores, which are verbose-biased and
  hackable ([Compute as Teacher, arXiv:2509.14234](https://arxiv.org/pdf/2509.14234)).
- **Anchor with a rule-based verifier.** Qwen-AgentWorld mixes judge rubric and verifier at a 9:1
  ratio ([arXiv:2606.24597](https://arxiv.org/pdf/2606.24597)).
- Diagnosis: hacking comes from **collapsing a multi-dimensional objective into one scalar**
  ([survey arXiv:2604.13602](https://arxiv.org/pdf/2604.13602)).

## 7. Agentic / multi-turn RL (only if your Halo task is agentic)

- Recipe: co-design **environment, reward and policy**. Performance scales with environment
  complexity ([Practitioner's Guide, arXiv:2510.01132](https://arxiv.org/abs/2510.01132)).
- Turn-level plus outcome rewards against sparsity ([Klear AgentForge, arXiv:2511.05951](https://arxiv.org/pdf/2511.05951v1)).
- Environment hygiene: pin versions, cache tool calls, standardize error strings
  ([Fireworks](https://fireworks.ai/blog/multi-turn-rl-best-practices)).
- Tooling: prime-rl plus `verifiers` (Prime Intellect,
  [AIE 2026 workshop](https://ai.engineer/talks/modern-post-training-a-deep-dive-will-brown-prime-intellect)),
  [Tinker cookbook](https://github.com/thinking-machines-lab/tinker-cookbook),
  [Google OpenRL](https://opensource.googleblog.com/2026/06/introducing-openrl-a-self-hosted-post-training-api-for-fine-tuning-llms.html),
  SkyRL-Agent ([arXiv:2511.16108](https://arxiv.org/html/2511.16108v1)).

---

## 8. What RL actually buys — the adversarial read

- **Sharpening vs new capability.** Yue et al. ([arXiv:2504.13837](https://arxiv.org/pdf/2504.13837)):
  RLVR raises pass@1 but **base pass@k at large k ≥ RL pass@k**. RL reweights paths that already
  exist, and distillation can add new ones. Counter: the high-k decline comes from **overtraining
  on already-solved prompts** and hides real expansion ([arXiv:2606.15455](https://arxiv.org/html/2606.15455)).
  *Invisible Leash*: support shrinkage outweighs expansion ([arXiv:2507.14843](https://arxiv.org/html/2507.14843v3)).
  **Open question.** For a hackathon, report **pass@1 and pass@k** so a judge can't call your
  gain "just sharpening".
- **Forgetting.** RL's Razor ([arXiv:2509.04259](https://arxiv.org/pdf/2509.04259), ICLR 2026):
  at matched new-task accuracy, **on-policy RL forgets less than SFT**, and **KL(new ‖ base) on
  the new task predicts forgetting**. Cheap to log, and a good secondary metric for the
  write-up. Caveat ([arXiv:2510.18874](https://arxiv.org/pdf/2510.18874v2)): with a uni-modal
  initial policy, SFT can be the more robust one.
- **What would the board look like if it were noise?** A GRPO reward curve is computed on the
  *training* prompts. It is not evidence about held-out eval. The eval delta has a noise floor
  set by eval n. **Compute it first**: the SE / paired-delta SD worksheet in
  [`POSTTRAINING.md`](../tracks/mistral/POSTTRAINING.md) is the owner's to fill. Variance sources to keep apart: eval-sampling (temperature > 0 →
  average several samples per item), training-seed, and data-draw.

---

## 9. Hackathon playbook (5 build days left, Dec 5 → Dec 10)

Ordered by expected value per GPU-hour. **Plumbing gates come first** and match `POSTTRAINING.md`.

1. **Freeze the estimand and noise floor today**, before any recipe run (worksheet, owner-computed).
2. **Baseline eval** of the candidate base or instruct model on the frozen eval set: greedy
   pass@1 plus sampled pass@k.
3. **SFT / forward-KL distill** to recover the pruned student. Full FT, chunked loss
   (Halo's `teacher-distill`).
4. **Only if time remains**: short RL or OPD on LoRA (rank 8–32 at ~10× LR). Difficulty-filter
   prompts on the *current* student, use G = 8, no KL, clip-higher, token-level loss, TIS on.
   Log entropy, length, the zero-std fraction and the train/infer logprob gap.
5. **Write-up hygiene**: one primary metric, a CI from the noise floor, pass@k next to pass@1,
   and a stated stop rule. A negative result, honestly framed, beats a max-over-checkpoints win.

**Don't, with 5 days left:** chase a new GRPO variant, sweep G, build a reward model, or
change the task after seeing eval numbers.

---

## 10. Research → Halo 1.3.0 coverage (checked 2026-12-05 against [`agent-docs/`](../../agent-docs/training-methods/README.md), docs + grep, no run)

| Research item (§) | In Halo? | Knob / gap |
| --- | --- | --- |
| DAPO token loss, clip-higher (§2) | yes | `loss_type: dapo` (async default), `epsilon_high` (inert at `num_iterations: 1`) |
| Dr. GRPO (§2) | yes | `loss_type: dr_grpo`, `scale_rewards: none` |
| CISPO (§2) | yes | `loss_type: cispo` |
| Zero-std filtering (§2) | partial | `drop_degenerate_groups` drops tied groups. **No active/dynamic refill** (grep: 0 hits) |
| Batch-level advantage norm (ScaleRL) | yes | `scale_rewards: batch`, `scale_rewards_std_floor` |
| MaxRL, RLRR rank advantages | yes | `use_maxrl`, `use_rlrr` |
| TIS / MIS (§5) | yes | `vllm_importance_sampling_*`. Trajectory masks `isr_geo_band_*`, `isr_veto_min`, `isr_opsm_delta`, breaker `skip_update_masked_frac`, `isr_engine_reference` |
| Score centering (sampler ≠ trainer drift) | yes | `score_centering_weights` (SGLang only) |
| Overlong handling | yes | `mask_truncated_completions`, reasoning cap and length reward |
| Rubric rewards (§6) | yes | `judge` term over `requirements`, veto judge over `checks`, `exponent`, mixable with `accuracy` / `reward_model` / `whitecircle` |
| Rubric Dropout (§6) | **no** | add: sample a subset of `requirements` each step |
| On-policy distill, **separate teacher** (§3) | **no** | only off-policy `teacher-distill` (`reverse_kl` / JSD / top-k), plus online SDPG with a *self-hinted* teacher |
| Multi-turn agent RL (§7) | yes | async environmental GRPO, sandbox / custom envs, `train_on_sampled_tokens` |
| Offline difficulty filter, curriculum tooling | **no** (recipe-level only) | script outside Halo |
| pass@k eval, KL-to-base forgetting probe (§8) | **no** | add to the eval script |
| ScaleRL sigmoid early-run fit (§1) | **no** | offline analysis on Trackio logs |
| Preference | yes | DPO with 15 TRL `loss_type`s, combinable (`[sigmoid, sft]`), KTO, SMPO (no ref), reward modeling |

---

## Sources

Primary or near-primary (abstract or listing seen): DAPO, ScaleRL
([arXiv](https://arxiv.org/abs/2510.13786), [ICLR](https://iclr.cc/virtual/2026/oral/10010608)),
Olmo 3, Rufus-Air, 2610.22019, Predictable GRPO, 2607.00152, the OPD papers in §3, TinyLoRA,
2511.08567, 2512.23165, FP16 mismatch, RaR, Rubric Dropout, RL's Razor, Yue et al.
Secondary (⚠): [Sundeep Teki guide](https://www.sundeepteki.org/advice/the-complete-guide-to-post-training-llms-how-sft-rlhf-dpo-and-grpo-shape-llms)
(**it misnames DAPO; do not cite it**), [OlmoRL mirror](https://books-1k9.pages.dev/en/olmo-3/olmorl-grpo),
[Cameron Wolfe on Olmo 3](https://cameronrwolfe.substack.com/p/olmo-3),
[HF RL wiki discussion](https://huggingface.co/datasets/rl-llm-wiki/knowledge-base/discussions/370),
[Prime Intellect GRPO glossary](https://primeintellect.ai/rl-glossary/grpo),
[Hitchhiker's Guide to Agentic AI](https://arxiv.org/pdf/2606.24937),
[Arcee: GRPO + LoRA with prime-rl](https://arcee.ai/blog/teaching-an-open-model-to-do-science),
[Ramp: post-training ensemble on Tinker](https://labs.ramp.com/research/post-training-ensemble-tinker/).
