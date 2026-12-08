# Audit of `posttrain/synth/`

**Date:** 2026-12-08  
**Status:** Audit and brainstorm before any fix. Line numbers refer to the working tree at commit `85e022ab` plus the uncommitted `config.py` / `teachers.py` changes (multi-provider `served` map). The live output inspected is `datasets/out/synth/physics/` (4 kept rows).

The pipeline is well organized: a role chain ([teachers.py](../synth/teachers.py)), a writer, a sidecar holding every attempt, method exports ([export.py](../synth/export.py)) and a Hub publish with append ([publish.py](../synth/publish.py), [merge.py](../synth/merge.py)). The weak part is the **quality gate**. As written, it can keep rows whose reasoning is wrong, and the live physics output already contains one.

## 1. Bugs that let bad data through

### A. The physics teacher works backwards from the gold answer

The prompt in `teachers.py:121,160` gives the teacher the target answer ("arrives at a known answer"), so a bad gold produces fake reasoning. Row 2 of `datasets/out/synth/physics/train.jsonl` shows it: the gold altitude is 3.7e9 m, and the teacher made up `g_eff = 2.9e-5 m/s²` to reach it. The row passed the check and is in train. WebInstruct gold answers are noisy, so this will keep happening.

**Fix:** have the teacher solve without seeing the gold, then compare its answer to the gold. On disagreement, either drop the row or try once more with a hint, and mark that row `hinted` in the sidecar. Repeated disagreement on one item also flags a likely wrong gold.

### B. The check can always pass

- **Split mode:** the answer role is told to copy the gold (`teachers.py:139`), so `Final:` always matches. The reasoning itself is never checked.
- **Single mode, `Final:` missing:** the code appends `Final: {gold}` to whatever the teacher wrote (`teachers.py:184-189`), even when that reasoning reached a different number.
- **Grounded:** if the answer does not mention the citation, it is replaced with `D'après {cid}: {span}` (`teachers.py:270`), which rewrites the row until the check passes.

**Fix:** remove all three rescues. Read the final answer only from the reasoning text, and add an LLM judge that checks the reasoning, not just the format.

### C. `check_row` only checks structure

[`fr_regulated/verify.py::check_row`](../datasets/fr_regulated/verify.py) checks fields, citations, span containment and PII. For `refuse_*` and `abstain` labels nothing confirms the assistant actually refused or abstained, so a confident answer labeled `refuse` passes. Those labels make up 75% of grounded seeds, since `LABEL_TYPES` cycles evenly through four types (`grounded.py:36,81`).

### D. Running again adds nothing new

`iter_physics_hub` always shuffles with `seed=0`, and ids are positional (`phys-{kept:05d}`, `template.py:44`). A second run fetches the same rows, pays for the API calls again, and append mode then drops them all as duplicates. `seed_id_from_question` (`template.py:140`) exists but is never used.

**Fix:** build ids from a content hash and add a seed/offset option. Before calling the API, skip seeds already in the local or Hub sidecar.

### E. The RL exports are mostly empty

The sample loop stops at the first kept attempt (`template.py:121`, `grounded.py:305`), so:

- `grpo_offline` groups are size 1 with reward 1, which gives GRPO no learning signal.
- `dpo` only gets a pair when the first attempt fails; it currently has 0 rows.
- `traces` is always empty: nothing writes a `trace` field, and `tool_trace` is declared in [taxonomy.yaml](../synth/taxonomy.yaml) but not built.

**Fix:** add `--sample-all`, which always draws k samples when an export needs them.

## 2. Correctness and licensing risks

- **Hardcoded holdout check:** `grounded.py:232` refuses any `doc_id` starting with `"franchise"`. It should use the pack's holdout ids, which `require_train_doc` already computes.
- **License:** the dataset card always says `license: apache-2.0` (`publish.py:239`), but web seeds carry their page's own license. AGENTS.md says to keep CC-BY-NC-SA off the Hub. Publish should read the licenses in the sidecar and refuse or adjust.
- **Merge:** train and sidecar ids are remapped separately (`merge.py:130-137`), so after an append a row's train id and sidecar id can differ, which breaks the link between them.
- **Writer:** it opens files in `"w"` mode (`writer.py:33-34`), so a local rerun overwrites the last run. It never flushes, so a crash loses buffered rows, and there is no resume.
- **Publish:** each file is a separate `upload_file` commit, so a failure partway through leaves the Hub repo half-updated. One `create_commit` would make it atomic.
- **Unclean inputs:** WebInstruct `{eq}…{/eq}` markup goes into the student prompt unchanged (row 1 of the physics train file).

## 3. Code hygiene (repo rules)

- Function-local imports: `teachers.py:62,111-112`; `config.py:120`, which also has a broad `except Exception`; `merge.py:152`; `export.py:228,234`; `template.py:24`.
- Dead code: `_ = policy` (`grounded.py:173`) and `_ = kept` (`grounded.py:307`).
- Template mode only does physics: the system prompt says "physics problem" and the source is hardcoded, so `--domain math` would still pull physics.
- Taxonomy settings are ignored: `caps` is never enforced. Topic matching gives every physics row the topic `"physics"`, and difficulty is guessed from text length only (`meta.py:68`).

## 4. What to add, by expected payoff

| # | Addition | Why |
| --- | --- | --- |
| 1 | Blind solve plus an LLM-judge gate (fixes A–C) | Turns the gate from format-only into a real check of the reasoning |
| 2 | Student pass@k difficulty (run Ministral-8B on `prompts.jsonl`) | Replaces the length guess. Drop items the student always or never solves and keep the middle for SFT/GRPO; the biggest gain for RL |
| 3 | Decontamination against [`hub/benchmarks.yaml`](../hub/benchmarks.yaml) eval sets (n-gram/MinHash) plus near-duplicate removal | WebInstruct overlaps public benchmarks, which would invalidate competition scores |
| 4 | Concurrency plus a response cache keyed on `prompt_hash`, and token/cost logging | Calls are fully sequential today; a cache makes reruns and resumes free |
| 5 | Seed sources from the taxonomy (hub/revision/filter per domain) | Opens math, medicine and other domains without new code |
| 6 | Tool-verified numerics (sympy/python on the reasoning's arithmetic) | Cheap and exact for physics/math |
| 7 | Configurable label mix for grounded (e.g. 60/15/15/10), plus more than one train doc | Avoids teaching the model to refuse too often |
| 8 | `tool_trace` mode | Fills the empty `traces` export and serves the agentic evals |
| 9 | Held-out synth eval split per domain | Measures whether synth data helps before scaling it up |

## 5. Suggested order

1. **First PR:** fixes A–E. These are correctness problems and keep the current data from getting worse.
2. **Next:** items 2–4 from the table.
3. **Then:** the rest of the table.
