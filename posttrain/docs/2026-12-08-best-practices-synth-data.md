# Best practices for synthetic data generation

Use the train split (or our own source material) for templates and few-shot exemplars. Never use test or eval items, even paraphrased. Copying a benchmark's *format* is fine. Copying its *items* is contamination.

## Why eval items are off-limits, even as templates

- **Paraphrasing doesn't fix it.** Yang et al. (2023, "Rethinking Benchmark and Contamination for Language Models with Rephrased Samples") trained on rephrased MMLU and HumanEval test items and pushed a 13B model to GPT-4-level scores. n-gram decontamination checks missed it. The model learns the items, not the skill.
- **Seeding from an item leaks it.** If an eval question seeds generation, the synthetic data covers exactly that question's facts, distractors and reasoning path.
- **We lose our measuring stick.** Once eval items influence training, the eval can't be trusted to compare checkpoints or teacher mixes.

## What's fine and what isn't

| Use | OK? |
|---|---|
| The benchmark's public format (e.g. a 4-option MCQ with a clinical vignette and one best answer) | Yes |
| Train or dev split items as few-shot exemplars or seeds | Yes (dev only if we don't select checkpoints on it) |
| The benchmark's topic taxonomy or syllabus (e.g. the USMLE content outline) as a coverage list | Yes |
| Test items as exemplars, seeds or "inspiration" | No |
| Test items rewritten by an LLM | No |
| Looking at test failures and generating data on "that kind of question" | Risky: overfits to the eval. Fix gaps through the skill taxonomy, not by mirroring specific items. |

## Practices

1. **Generate from a taxonomy, not from examples.** Build a topic tree (specialty → subtopic → task type → difficulty) and pair it with personas and scenarios. Sample combinations for coverage. A few exemplars show the format; leaning on them makes every output look like them.
2. **Ground generation in references.** Give the teacher a source passage (textbook chapter, guideline, open-access paper) and ask for questions answerable from it. This cuts hallucination, which matters most in medicine, and records where each fact came from.
3. **Rotate few-shot exemplars.** Sample them at random from a train-split pool on each call. Fixed exemplars collapse outputs into one template.
4. **Verify answers.** Keep only items where several teachers or samples agree, or where a judge confirms the answer against the source passage. For MCQs, make sure exactly one option is defensible and balance the correct position across A/B/C/D.
5. **Filter for quality.** Score with a judge or rubric and drop the bottom slice. Drop trivially easy or ambiguous items; measure difficulty by whether a small model already gets them right.
6. **Deduplicate.** MinHash or embedding near-dup removal, within the synthetic set and against the real training data.
7. **Decontaminate against every eval we report**, after generation:
   - 13-gram (or 8-gram) overlap with the test sets
   - embedding cosine similarity above a threshold (around 0.85–0.9, tuned by inspecting hits)
   - an LLM judge on borderline pairs ("is this the same question?")

   Log what was removed.
8. **Record provenance on every row:** teacher model, prompt version, seed or source ID, and the filters it passed.
9. **Mix with real data.** Synthetic-only training drifts toward the teacher's style and errors. Keep real human-written data in the mix and ablate the ratio.
10. **Keep a canary eval.** Hold back one eval, or a small set written after generation, that no part of the pipeline touches. If the main benchmark rises and the canary doesn't, suspect leakage or overfitting.
11. **Check teacher licenses.** Some providers' terms restrict training competing models on their outputs. Note which teachers are allowed for which use.

## Medical domain

Safe seed and exemplar sources: MedQA train, MedMCQA train, PubMedQA labeled-train and artificial sets. Keep their test splits, MMLU's medical subsets and every other reported eval out of the generation pipeline entirely, and still run step 7 against all of them: public medical QA overlaps heavily across datasets and web scrapes.
