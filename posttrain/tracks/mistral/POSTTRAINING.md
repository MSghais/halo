# Mistral post-training track

Judged track: post-train a Mistral model with Halo on a task of your choice. Design notes and
freeze checklist live in this file and under [`docs/`](docs/). Do not invent a size table
outside the freeze worksheet below.

**Status:** scaffold + Modal configs. No recipe run. No claim.

## Plumbing vs recipe

| Kind | What | May replace brainstorm throughput? |
| --- | --- | --- |
| Path check (SFT) | 10 steps on the pinned / candidate Mistral load path | no |
| Path check (distill) | stock 3B-Base ← 8B-Base, chunked loss, LoRA as in Halo’s shipped recipe | **no** — different model from the 1.6–1.9B estimate |
| Recipe smoke | teacher-distill of the **pruned** student, full fine-tune, chunked loss | **yes** — only this measurement |
| Baseline file size | Ministral-3-3B-Instruct at ~2 bpw, **embedding included** | freezes the ≤ 1.0 GB bar |

A stock 3B←8B OOM or fit does not update the brainstorm’s 26–30 GB / ~1.3B tok-per-GPU-day figure.

## Estimand and freeze (owner)

Owner picks the task and eval set, then computes (owner worksheet — **not** delegated):

- per-arm SE = √(p(1−p)/n)
- paired-delta SD ≈ √2 × SE
- n so the expected effect is ≥ 2× that SD

Agent checks the arithmetic after; agent does **not** produce SE / required-n. If the eval
cannot reach that n, change the task before any recipe run.

**Worksheet (fill before any eval harness).** Catalog nominal n when math is the task:
GSM8K test `n = 1319`, MATH-500 `n = 500`. Pick baseline p (or measure it), then:

```text
SE = sqrt(p * (1 - p) / n)
paired_delta_SD ≈ sqrt(2) * SE
min_detectable_effect ≈ 2 * paired_delta_SD   # if that is your ≥2× SD bar
```

**Pre-registered stop:** if that minimum detectable effect is larger than the improvement you
can believably get from ~10 days of LoRA training, change the eval set or the task. Do not
run the experiment to find out.

| Field | Frozen value |
| --- | --- |
| Task | _UNFROZEN_ |
| Eval set (path under `eval/`) | _UNFROZEN_ |
| n | _UNFROZEN_ (GSM8K test = 1319; MATH-500 = 500 if used) |
| Baseline accuracy p (or state “not yet measured”) | _UNFROZEN_ |
| SE = √(p(1−p)/n) | _UNFROZEN — owner computes_ |
| Paired-delta SD ≈ √2 · SE | _UNFROZEN — owner computes_ |
| Expected effect and ≥ 2× SD check | _UNFROZEN — owner_ |
| Primary metric | _UNFROZEN_ (Track Rules) |
| Threshold | _UNFROZEN_ |
| Stop rule | _UNFROZEN_ (use MDE stop above until Track metric lands) |

Brainstorm stop (not scheduled by the scaffold plan): distilled-pruned-mxfp4 (≤ 1.0 GB) must beat
Ministral-3-3B-Instruct at ~2 bpw (≤ 1.0 GB) by more than the paired noise floor at equal file
size, or the write-up is a negative result. Freeze the **measured** ~2 bpw file size (embedding
included) before treating that bar as true — the brainstorm’s 0.88 GB leaves out ~0.1–0.2 GB.

## Configs

Field sets follow Halo `examples/` (see [`configs/README.md`](configs/README.md)).
Pick train / eval from [`datasets/catalog.yaml`](datasets/catalog.yaml); do **not** train on
rows with `eval.train_policy: never` (or GSM8K/MATH test splits under `train_split_only`).

| File | Method | Role |
| --- | --- | --- |
| `configs/path_smoke_gemma4_lora.yaml` | `sft` | Modal+Halo plumbing on Gemma 4 E2B (DeepMind track). **Not** a Mistral submission. Train: catalog `chat_ultrachat`. |
| `configs/sft_path_check.yaml` | `sft` | Ministral-3-3B-Base, ~10 steps. Train: `chat_ultrachat`. |
| `configs/distill_path_check.yaml` | `teacher-distill` | Stock 3B←8B, chunked loss, LoRA. Path result only. Train: `instruct_tulu3`. |

Recipe smoke (pruned student, full fine-tune) is a later YAML — only that run’s memory / tok/s may
replace the brainstorm estimate.

There is no `examples/sft/mistral/` in Halo docs as of 2026-11-29. Ministral 3 is a generic
`AutoModelForCausalLM` path and may be refused. Refusal of both the VLM wrapper and an extracted
text tower is a **stop** — do not write a loader in this repo.

Always dry-run first (`scripts/launch_halo.py --dry-run` or Modal `::dry_run`).

## Modal path checks

Cloud GPU CLI (setup, flags, SFT/distill, domain mixes, volumes):
[`modal/README.md`](modal/README.md). From repo root:

```bash
# 1) Prove the image on Gemma 4 E2B (plumbing — not a track claim)
modal run modal/halo_app.py::launch \
  --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10

# 2) Ministral SFT path check (after TRACK.md pins)
modal run modal/halo_app.py::launch \
  --method sft --config sft_path_check.yaml --max-steps 10

# 3) Distill path check — record as path result only
modal run modal/halo_app.py::launch \
  --method teacher-distill --config distill_path_check.yaml --max-steps 20
```

## Scripts

| Script | Role |
| --- | --- |
| [`scripts/launch_halo.py`](scripts/launch_halo.py) | Print Modal/Halo argv locally (no GPU). |
| prune (not yet) | After path check passes only. |

Do **not** write the prune script until the path check passes (both load failures → stop).
Requirements when written:

- deterministic depth prune (block-importance metric, seeded);
- perplexity before/after on a held-out shard;
- one day, depth only; stop before width pruning if the perplexity jump is not worth a second day;
- script + seed + config are part of the White Circle rerun artifact.

## Eval

`eval/` stays empty until the freeze above names a set. No hand-written fixture in a shape the
eval tool never emits.

## Runs

`runs/` is gitignored. Record peak memory, tok/s, Halo version, config path, and what broke.
Path-check numbers stay labelled **path result**. Recipe-smoke numbers may update the brainstorm
estimate once.

## Dec 1+ checklist

Blocked on: acceptance, [`resources/TRACK.md`](resources/TRACK.md) filled, credits present,
and (for any claimed number) the freeze table above.

1. Copy SFT YAML → `--dry_run` → 10 SFT steps. If `mistral3` VLM refused, extract text tower once
   and retry. Record outcome under `runs/`.
2. Distill path check: 3B-Base ← 8B-Base, chunked loss, ~20 steps. Probe: student params get
   gradient; teacher params do not. Record peak memory / tok/s as **path result only**.
3. Depth-prune script + perplexity before/after. Stop or continue per the script rules above.
4. Recipe smoke: pruned-student teacher-distill. Record peak memory / tok/s; replace brainstorm
   estimate with **this** measurement only.
5. Baseline: export Ministral-3-3B-Instruct at ~2 bpw; record file size **including embeddings**;
   freeze whether ≤ 1.0 GB; accuracy on the frozen eval is the baseline row. Paired comparison
   vs distilled student is a later plan.
6. Handoff: write what ran into this README; continue on credits or drop. Durable facts →
   `knowledge/literature/open-weight-base-models.md`. No new hypothesis doc. No uv member unless
   `scripts/` cannot run without one.

## Candidate recipes (ideas, 2026-12-01 — unrun, no claim)

Brainstorm only. Nothing here is chosen. Choice waits on acceptance, Track Rules, and the frozen
task / eval table above. There is no wiki directory in this folder, so the ideas live here rather
than in a new file (CLAUDE.md §2).

| ID | Idea | Fits rules? | Main risk |
| --- | --- | --- | --- |
| A | Depth-prune Ministral-3 text tower → distill from same-family Base teacher → mxfp4 to ≤ 1.0 GB | **Unknown** — organiser question in `resources/TRACK.md` | Most engineering for a 10-day window; may not count as “a Mistral model” |
| B | Plain LoRA SFT of a Ministral on one verifiable task (e.g. GSM8K-style math) | Yes | Low novelty; `math-lora` trains on ~21% of GSM8K train (see memory note on the GSM8K dependency) |
| C | `teacher-distill` 8B-Base → 3B on a narrow task, no pruning | Yes (stock Halo path) | Gain may be below the paired noise floor |
| D | JEPA / latent-objective auxiliary loss during post-training | Probably | Research bet, not a 10-day recipe; H0 history shows noise-floor problems |

Working lean (not a decision): **C**, with **A** as a stretch only if the organiser confirms a
derivative counts. Reason: C is the only one that is both rule-safe and sizeable.

Adversarial read — what would a win look like if it were noise?
- Win margin below the paired-delta SD on the frozen eval → negative result, not a win.
- Final standings use hidden data and a White Circle rerun; a recipe tuned on the public eval can
  drop there.
- For A, the bar is the ~2 bpw Ministral-3-3B-Instruct file at equal size (see Stops).

Cheap no-credit work while gated: finish `datasets/validate.py` / `convert.py` preflight; freeze
task + eval and compute SE / paired-delta SD (owner); send the organiser question; measure the
~2 bpw baseline file size with embedding included.

## Stops (scaffold plan)

- Not accepted by Dec 1 → remove this workshop.
- Track Rules exclude a pruned derivative, or pin a different model → restate before compute.
- Both VLM and text-tower loads fail → stop; do not write prune.
- No credits on Dec 1 → leave scaffold; do not substitute `slm-tune`.
- Depth-prune perplexity not worth a second day → no width pruning.
- Measured ~2 bpw file (embedding included) already over 1.0 GB → fix the equal-size bar here
  before any later comparison is treated as the claim.
