# Halo Competition — page facts

**Fetched:** 2026-11-29  
**Source:** [https://whitecircle.com/halo/competition](https://whitecircle.com/halo/competition)  
**Terms:** [https://whitecircle.com/halo/competition/terms](https://whitecircle.com/halo/competition/terms) (last updated 2026-11-26)

Re-check against the live page before relying on any row. `/halo/competition/rules` returned 404
on the fetch date; per-track pins are expected after acceptance (FAQ).

## Timeline

| Milestone | Date |
| --- | --- |
| Applications close | Nov 30 |
| Discord invite | after acceptance (during the application window) |
| Build window | Dec 1 → Dec 10 |
| Rerun and judge | Dec 11 → Dec 17 |
| Winners | Dec 18 |

## Overview (as stated on the page)

| Item | Value |
| --- | --- |
| Organizer | White Circle |
| Location | Online |
| Tracks | **20** (do not reuse older 16/17/19 counts from secondary sources) |
| Teams | 1–4 people |
| Open to | AI researchers, engineers, scientists, PhD students |
| Runs on | Halo |
| Cash (page total) | $200k |
| Compute / API credits | $1.5M total, free for every accepted participant |

## Prizes (page text)

- Top three overall: $30k / $15k / $10k
- Every track: $5k / $3k / $1k plus a special prize from each partner
- AWS also awards “Best overall project” across tracks

**Conflict cached, not resolved:** 19 tracks × ($5k+$3k+$1k) + overall $30k+$15k+$10k is more than
the stated $200k. Do not invent a reconciliation.

## This workshop’s track

**Best Mistral post-training** — “Use Halo for post-training a Mistral model on a task of your
choice.” Judged by White Circle and Mistral (judged track, not a measured optimization track).

Optimization tracks (White Circle measures on their hardware) are out of scope for this directory.

## Partner tracks (page list)

| Partner | Tracks |
| --- | --- |
| OpenAI | gpt-oss optimization; gpt-oss post-training |
| Google DeepMind | Gemma optimization; Gemma post-training |
| Mistral | Mistral optimization; Mistral post-training |
| Thinking Machines | Inkling optimization; Inkling post-training |
| NVIDIA | Nemotron optimization; Nemotron post-training |
| Hugging Face | HF optimization; HF post-training |
| Modal / Baseten / Nebius Token Factory / Firecrawl / OpenRouter / Lovable | one “best use of” each |
| White Circle | Best use of White Circle (agent RL trajectories scored by White Circle) |
| AWS | Best overall project |

Tally (matches the page's 20): 6 partners × 2 (optimization + post-training) = 12, plus 6
“best use of” (Modal, Baseten, Nebius, Firecrawl, OpenRouter, Lovable) = 18, plus Best use of
White Circle = 19, plus AWS Best overall = 20.

Scoring type: the 6 optimization tracks are **measured** (White Circle rerun). The other 14 are
**judged** by White Circle and the partner, with leading recipes rerun.

## Scoring (FAQ + terms §7)

- **Optimization tracks:** White Circle reruns on their hardware; only their measurement counts.
- **Other tracks (including this one):** judged by White Circle and the partner; leading recipes
  are still rerun for reproducibility.
- Live leaderboard is provisional. Final standings can use **hidden data** and can disagree with
  the leaderboard.

## FAQ excerpts (page)

- Free to apply and take part.
- Acceptance is discretionary; they want evidence you have trained or optimized models.
- Partner-company employees may enter (terms restrict the track that partner judges).
- Own GPUs optional; partners provide credits to accepted participants.
- Multiple tracks allowed; one team per track.
- Prior work allowed if the submission uses Halo and that track’s partner technology.
- You keep ownership; entering lets White Circle and the partner rerun and publish results.
- Final submission must be open (public code and configs). Track-specific requirements appear if
  accepted.
- Partial attendance is fine if something runnable is submitted by Dec 10.

## Apply

Owner applies (agent does not submit forms). Link on the competition page (“Apply”). Discord
opens only after acceptance.
