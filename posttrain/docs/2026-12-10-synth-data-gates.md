# Synthetic data gates (2026-12-10)

Three gates added to `posttrain/synth/`. The operating practices remain in [best practices for synthetic data](2026-12-08-best-practices-synth-data.md).

## 1. On-policy, length-matched DPO

DPO pairs come only from student pass@k rollouts (`check.student.rollouts`), never from teacher sidecar attempts.

- Chosen: shortest program `match`
- Rejected: closest-length program `mismatch`
- Drop when the longer side exceeds 1.5× the shorter (`MAX_LENGTH_RATIO` in `synth/export.py`)

Requires `--score-student` during generate or a later `synth.filter` pass. Offline GRPO still uses teacher sample groups.

Functions: `score_pass_at_k` in `synth/difficulty.py`, `build_dpo_rows` in `synth/export.py`.

## 2. Span entailment for grounded answers

Grounded `answer` rows must have every extracted claim entailed by the seed `support_span` (numbers and content words). A fresh web search is not proof.

Functions: `verify_claims_against_span` / `claim_supported_by_span` in `synth/claims.py`, called from `generate_grounded` in `synth/grounded.py`.

## 3. Publishable licence before seeding

`require_publishable_license` runs before the first teacher call on Hub/template sources, and skips web pages whose label is missing, unknown, or non-commercial.

Functions: `datasets/prepare.py` `require_publishable_license`; callers in `synth/template.py`, `synth/generate.py`, `synth/grounded.py` `fetch_web_seeds`, `synth/webseeds.py`.
