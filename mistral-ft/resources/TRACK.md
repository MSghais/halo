# Mistral post-training — Track Rules stub

**Status (rechecked 2026-12-01):** `/halo/competition/rules` still **404**. Public competition
page still says track-specific requirements appear once accepted. Owner has **not** recorded
acceptance in this file.

| Gate | State 2026-12-01 |
| --- | --- |
| Acceptance confirmed by owner | **unconfirmed** — fill before treating any Ministral GPU run as track work |
| Track Rules copied here | **blocked** — page unpublished |
| CPU data / config preflight | **allowed** — costs no credits (this plan) |
| Modal H100 path checks / recipe | **blocked** until acceptance + pins below are filled (or written organiser answer) |

If not accepted: delete this workshop or fold it into the brainstorm (workshop README). Do not leave
a stale scaffold.

## Pins (fill from Track Rules)

| Field | Value | Source / date |
| --- | --- | --- |
| Halo version (image / git SHA) | **Provisional Modal pin:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` — replace when Track Rules publish | Halo 1.3.0 release notes / docs 2026-12-01; **not** official Track pin |
| Pinned Mistral model(s) | _TBD_ | |
| Does a pruned / distilled derivative count as “a Mistral model”? | _TBD — ask organisers_ | |
| Primary metric | _TBD_ | |
| Hardware for official rerun | _TBD_ | |
| Submission format | _TBD_ | |
| Validity / limits | _TBD_ | |
| Hidden-data / eval rules | _TBD_ | |
| Rerun budget | _TBD_ | |

## Organiser question

> For Best Mistral post-training: does a depth-pruned (and optionally width-pruned) Ministral-3
> text-tower derivative, distilled from a same-family Ministral-3 Base teacher and quantized in
> Halo, count as “a Mistral model”? If the track pins a specific checkpoint (e.g. Mistral Small 4),
> which one?

Ask on Discord after acceptance, or email hello@whitecircle.com / halo@whitecircle.ai.

## Local / Modal Halo install

```text
# Modal (workshop): see ../modal/README.md — HALO_IMAGE in ../modal/halo_app.py
# Prefer Modal Image Builder ≥ 2025.06 (Halo human-docs/modal.md), or pin
# typing_extensions>=4.14 and aiohttp>=3.12 on a legacy builder.
#
# Optional laptop launcher (no GPU needed for --dry-run):
#   uv sync --group halo
#   uv run --group halo whitehalo launch sft <cfg> --dry-run
# whitehalo doctor / setup need a Hopper or Blackwell GPU — skip on RTX 3050 (SM86).
#
# Local docker (verify against Track Rules when published):
#   docker pull public.ecr.aws/whitecircle/halo:hopper-1.3.0
```

Record the exact command and version string used for every run under
`../runs/` (local) or Modal volume `halo-competition-runs` (`/runs/<run_id>/meta.json`).
