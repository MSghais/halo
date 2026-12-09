# Synth agent overview

Should `posttrain/synth/` use an AI agent (LangGraph, LangChain, deepagents) to generate better data? Short answer: not inside the per-row generation path, but yes around it.

**Status (2026-12-08):** Phase 1 done — plain-Python bounded controller (`controller.py`: teacher_pool fallback, one critic-reviser, optional student pass@k). LangGraph / DeepAgents / curator HITL remain deferred (Phase 2).

## Current pipeline

`posttrain/synth/` runs a fixed chain per row: question → reasoning → answer. Checks follow:

- **Template mode:** blind solve against gold `Final:`, optional one teacher-pool fallback, one gold-hinted retry, cross-family judge, optional one critic revise, optional student pass@k band (`gate_template_row`).
- **Grounded mode:** label check (answer, refuse or abstain) against the seed's `label_type` (no teacher pool in Phase 1).

It also records provenance (`meta.py`), deduplicates by fingerprint (`merge.py`) and publishes to the Hub (`publish.py`). That shape is right for producing data: deterministic, repeatable, cheap per row.

## Why not make per-row generation agentic

- **Cost:** 5 to 20 times more tokens per row.
- **Provenance:** "seed + prompt version + teacher" no longer explains a row.
- **Drift:** an agent revising its own output drifts toward what the judge likes, not what is correct.

## Where an agent pays off

1. **Outer-loop curator (highest value).** Runs between batches, not inside them. Reads a run's sidecar: check failures, judge rejections, label mismatches, answer-position skew, taxonomy coverage gaps, near-duplicates. Proposes new `taxonomy.yaml` leaves, question-template changes, and which teacher to drop per domain. A human approves; the deterministic pipeline reruns. Writes proposals only, never edits configs itself.
2. **Source discovery for grounded mode.** An agent with `websearch/` and the `licensing.yaml` allowlist finds and ranks reference passages for underrepresented topics, writing a source pack the pipeline generates from. The licence filter stays in code.
3. **Agentic data itself.** Tool-use or multi-turn trajectories (cf. `hub/agentic/` evals) need an agent loop because the trajectory is the data. A separate generator from template and grounded modes.
4. **Bounded critic-reviser step.** ~~A row that fails the judge gets one revision…~~ **Shipped in Phase 1** via `controller.gate_template_row` (`limits.critic_revise`).

## Frameworks

| Option | Fit |
|---|---|
| LangGraph | #1 or #3 if they need checkpointed state, human-in-the-loop approval, resumable graphs. Heavy for #4. |
| LangChain | Probably unneeded: `providers/` already has a retrying OpenAI-compatible client. |
| deepagents | Long-horizon planning with scratch filesystem and subagents. Plausible for the curator (#1); overkill elsewhere. |
| Plain Python + native tool-calling | Enough for #2 and #4; consistent with the codebase. **Phase 1 uses this for the per-row controller.** |

## Recommendation

1. Keep the generation path deterministic. **Done (controller is a state machine, not an LLM agent).**
2. Add the critic-reviser step (#4) first. **Done.**
3. Build the curator (#1) as a separate `synth/curate` entry point that writes proposals only. **Phase 2.**
4. Adopt LangGraph only if #1 or #3 grows into a multi-step loop with approval gates. **Still deferred.**

## Success metric (for the later curator)

Primary: held-out eval after a tiny SFT. Secondary: keep-rate / band histogram. Do not optimize for “agent kept more rows.”

See also: [best practices for synthetic data](2026-12-08-best-practices-synth-data.md).
