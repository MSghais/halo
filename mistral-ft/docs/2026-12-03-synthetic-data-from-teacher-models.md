# Synthetic training data from teacher models

**Date:** 2026-12-03  
**Status:** Proposed workflow; no teacher-generated data has been produced or trained on.

This note covers making SFT data by having a stronger model write it. Logit distillation is a different technique: [configs/templates/distill_base.yaml](../configs/templates/distill_base.yaml) uses `teacher-distill` with a KL loss and needs a teacher whose tokenizer matches the student's. Synthetic data has no such constraint, because the student only sees text.

See also [Screening post-training data before a full run](2026-12-02-post-training-data-selection.md) and [Combining knowledge from multiple LLMs](2026-12-02-combining-knowledge-from-multiple-llms.md).

## Two kinds of teacher

| Use | Teacher requirement | Where in this repo |
| --- | --- | --- |
| Logit distillation | Same `tokenizer_family` as the student | `teachers:` in [models.yaml](../models.yaml), `--method teacher-distill` |
| Synthetic data (this note) | Any model whose licence allows training on its outputs | No generator exists yet |

Every teacher in `models.yaml` is a **Base** checkpoint. A Base model continues text; it does not reliably follow a generation brief. Use an instruct or reasoning checkpoint to write the data. Whether outputs from a non-Mistral model are allowed in a Mistral-track submission is an **open question** for the organisers; record it in `resources/TRACK.md` before scaling.

## Pipeline

```mermaid
flowchart LR
  seeds["Seeds: taxonomy × real documents"] --> prompts["Prompt generation and evolution"]
  prompts --> answers["Teacher answers, N per prompt"]
  answers --> verify["Verify: programmatic check or rubric judge"]
  verify --> filter["Dedup, decontaminate, difficulty filter"]
  filter --> balance["Balance across the taxonomy"]
  balance --> train["Train student"]
  train --> evalstep["Held-out eval"]
  evalstep -->|"weak categories"| seeds
```

### 1. Seeds: diversity comes from here

- **Prompting for volume collapses diversity.** "Write 1000 questions" repeats the same phrasings, topics, and difficulty.
- **Build a taxonomy** (domain × subtopic × task type × difficulty × persona × format) and sample combinations as seeds. [datasets/fr_regulated/templates/questions.yaml](../datasets/fr_regulated/templates/questions.yaml) is already a small taxonomy: label type × citation × topic × persona.
- **Ground generation in real material.** Ask the teacher about a given document, code file, or problem, so it does not invent facts. The `fr_regulated` manuals under `documents/<domain>/train/` are this kind of source.
- **Evolve prompts** in the Evol-Instruct style: add constraints, require more steps, or combine two concepts, so difficulty rises.

### 2. Generation

- Spend on the **response** model. A cheaper model can write the prompts.
- **Sample N answers per prompt** (best-of-N, N = 4–8) at temperature around 0.7–1.0, then select. Generating costs far less than training on bad labels.
- Give the teacher a fixed system prompt that sets the target format, length, language, and tone. The student will copy the teacher's style, including filler such as "Certainly!".
- Keep the reasoning when the target needs it. Note that [configs/templates/ministral3-ultrachat.jinja](../configs/templates/ministral3-ultrachat.jinja) drops `reasoning_content`, so reasoning must sit inside the assistant `content` until the template handles it.
- Record the teacher id, revision, sampling parameters, and prompt hash on every row.

### 3. Verification: the step that matters most

Teacher agreement is not evidence of correctness. Check each row in the strongest way available:

| Data | Check |
| --- | --- |
| Math | Final answer equals the reference; or majority vote over N samples, keeping rows with high agreement |
| Code | Run unit tests in a sandbox |
| Structured output | Schema validation |
| Open-book QA (`fr_regulated`) | [verify.py](../datasets/fr_regulated/verify.py): `support_span` is a substring of the excerpt, the citation exists, no PII, label matches behaviour |
| Free text | LLM judge with a per-criterion rubric (correctness, instruction following, completeness). Use a different model from the generator to limit self-preference bias. |

Read 50 random rows by hand at each stage. They catch failures no metric does.

### 4. Filtering

- **Deduplicate** exactly, then near-duplicates (MinHash, or embedding cosine at or above about 0.9).
- **Decontaminate** against every eval in [hub/benchmarks.yaml](../hub/benchmarks.yaml) and `hub/tasks/`. [datasets/validate.py](../datasets/validate.py) already has n-gram overlap and `never_train` checks. A teacher may have memorised benchmark items, so check generated rows too, not only the seeds.
- **Filter by difficulty.** Run the student (or its base) on each prompt. Drop prompts it already solves every time, and prompts the teacher itself fails. The middle band teaches the most.
- **Quality before quantity.** 1k–10k checked rows often beat 100k unchecked ones (LIMA, s1).

### 5. Balance and format

- Cap each taxonomy cell so no single category dominates.
- Include refusals, abstentions, and ambiguous requests. The `fr_regulated` label types (`refuse_decision`, `refuse_pii`, `abstain`) already do this.
- Keep rejected-but-plausible answers. Each one paired with a verified answer is a ready DPO pair.
- Write rows as `messages` so they pass `validate.py` with the student's chat template and `max_length` (2048 in the current templates).

### 6. Close the loop

Train a small pilot, evaluate it, find the weak categories, and generate more for them only. Keep a human-checked eval set that the generator never sees. For `fr_regulated` that means holdout documents only, as the pack already requires.

## Pitfalls

| Pitfall | Guard |
| --- | --- |
| Plausible hallucinations pass a lenient judge | Ground in documents; prefer programmatic checks |
| Teacher style leaks into the student | Fixed system prompt; strip boilerplate openings |
| Benchmark contamination inflates scores | Decontaminate generated rows, not just seeds |
| Model collapse over repeated synthetic generations | Mix in real data; do not regenerate from a student's outputs repeatedly |
| Licence or track-rule breach | Record teacher licence; confirm the track rule before submission |

## Record for each synthetic set

| Field | Record |
| --- | --- |
| Teacher | Model id, revision, licence, sampling parameters |
| Seeds | Taxonomy version, source documents, count per cell |
| Verification | Method per row type, pass rate, judge model and rubric |
| Filtering | Rows removed by dedup, decontamination, difficulty |
| Output | Rows, tokens, length percentiles from `validate.py` |
| Outcome | Pilot score change against the same-token real-data baseline |

This note describes a method; it does not report results or establish eligibility for any track.
