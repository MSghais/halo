# Synth agent overview (brainstorm, for later)

Should `posttrain/synth/` use an AI agent (LangGraph, LangChain, deepagents) to generate better data? Short answer: not inside the per-row generation path, but yes around it.

## Current pipeline

`posttrain/synth/` (about 3k lines of plain Python) runs a fixed chain per row: question → reasoning → answer. Checks follow:

- **Template mode:** gold `Final:` match, then a judge from another model family confirms the reasoning supports it.
- **Grounded mode:** label check (answer, refuse or abstain) against the seed's `label_type`.

It also records provenance (`meta.py`), deduplicates by fingerprint (`merge.py`) and publishes to the Hub (`publish.py`). That shape is right for producing data: deterministic, repeatable, cheap per row.

## Why not make per-row generation agentic

- **Cost:** 5 to 20 times more tokens per row.
- **Provenance:** "seed + prompt version + teacher" no longer explains a row.
- **Drift:** an agent revising its own output drifts toward what the judge likes, not what is correct.

## Where an agent pays off

1. **Outer-loop curator (highest value).** Runs between batches, not inside them. Reads a run's sidecar: check failures, judge rejections, label mismatches, answer-position skew, taxonomy coverage gaps, near-duplicates. Proposes new `taxonomy.yaml` leaves, question-template changes, and which teacher to drop per domain. A human approves; the deterministic pipeline reruns. Writes proposals only, never edits configs itself.
2. **Source discovery for grounded mode.** An agent with `websearch/` and the `licensing.yaml` allowlist finds and ranks reference passages for underrepresented topics, writing a source pack the pipeline generates from. The licence filter stays in code.
3. **Agentic data itself.** Tool-use or multi-turn trajectories (cf. `hub/agentic/` evals) need an agent loop because the trajectory is the data. A separate generator from template and grounded modes.
4. **Bounded critic-reviser step.** A row that fails the judge gets one revision with the judge's feedback, then is checked again. A fixed extra step in the chain, not an agent. Cap at one or two retries; log the revision in the row metadata.

## Frameworks

| Option | Fit |
|---|---|
| LangGraph | #1 or #3 if they need checkpointed state, human-in-the-loop approval, resumable graphs. Heavy for #4. |
| LangChain | Probably unneeded: `providers/` already has a retrying OpenAI-compatible client. |
| deepagents | Long-horizon planning with scratch filesystem and subagents. Plausible for the curator (#1); overkill elsewhere. |
| Plain Python + native tool-calling | Enough for #2 and #4; consistent with the codebase. |

## Recommendation

1. Keep the generation path deterministic.
2. Add the critic-reviser step (#4) first: cheap and measurable.
3. Build the curator (#1) as a separate `synth/curate` entry point that writes proposals only.
4. Adopt LangGraph only if #1 or #3 grows into a multi-step loop with approval gates.

## Open question

Which metric decides whether a change helped: judge pass rate, held-out eval delta after a small SFT run, or both? Without it the curator has nothing to optimize. Settle this before building #1.

See also: [best practices for synthetic data](2026-12-08-best-practices-synth-data.md).
