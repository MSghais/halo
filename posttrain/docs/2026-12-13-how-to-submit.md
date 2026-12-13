# How to submit: final hand-in (Dec 13)

Read 2026-12-13 from the organisers' Notion page
[How to submit](https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8)
(pasted copy; the page renders client-side), checked against the branch's `AGENTS.md`.
Replaces [2026-12-02-how-to-submit.md](2026-12-02-how-to-submit.md), whose dates are stale.

## Deadline

| Timezone | Cutoff |
| --- | --- |
| PT | Dec 13, 11:59 PM |
| ET | Dec 14, 2:59 AM |
| **UTC** | **Dec 14, 7:59 AM** |
| CET | Dec 14, 8:59 AM |

Nothing pushed after the cutoff counts, on GitHub or on HuggingFace. The writeup can be edited until the cutoff.
Judging and reruns Dec 14–20; winners announced Dec 21 on Discord; 14 days to verify ID and send tax/payment details.

## What the submission is

- The code in the **public fork** at the cutoff, with `competition/submission.yaml` and
  `competition/SUBMISSION.md` filled in and `final_review: true`.
- It must match the latest code in the private repo; the App compares them and flags a mismatch.
- **Several tracks are allowed:** one branch per track in the same repo, each with its own manifest.
  For us: `ft-inkling`, `ft-gemma`, `ft-mistral`, `ft-nemotron`, `ft-hf`. Never `work`.
- Without a public-fork push, the judges use the private repo's latest logged commit, with **no writeup points**.
- Repo limits: no file over 10 MB, changed files under 100 MB including history, no symlinks, no submodules,
  no vendored `.git`. Link checkpoints and datasets, don't commit them.

## Manifest fields that matter

| Field | Rule |
| --- | --- |
| `track` | Exact ID (`ft-mistral`, …); a typo counts in no track |
| `result.*` | Base vs trained, same eval, same seed and data, at least 3 repeats each; never an unmeasured number |
| `run.command`, `run.hardware` | One command, fresh clone, no token, no install, no upload, fits the 30-minute rerun; GPU as measured |
| `finetune.checkpoint`, `finetune.dataset` | Public HF repos |
| `finetune.eval_command` | One command that scores base and trained; judges rerun it on fresh items |
| `finetune.post` | X post that links the writeup (required on `ft-*`) |
| `writeup` | Public HF Space or Lovable page, no sign-in |
| `partner_tracks` + section 6 | Each partner only if also in the writeup's Platforms used table |
| `trajectories` | HF URL of the scrubbed archive (or a committed path if under 10 MB) |
| `builds_on` | Every reused published work |
| `agents` | Every coding agent and model used (Codex and Claude Code) |
| `final_review` | `true` only on the judged commit, after section 7 is read |

`SUBMISSION.md` mirrors the manifest, names the public-fork branch and repeats no number the manifest lacks.

## Writeup

Covers: what and why (base model, task, why it matters); method (Halo method, reward, key settings);
before/after results and why those benchmarks; how to reproduce; every third-party model and dataset
with versions; `Team lead: @handle`; a **Platforms used** table (platform → what ran there, how much).
No filler: writeup quality is scored.

## HuggingFace

Model and datasets public. Cards say they are for the White Circle Halo Competition and that the model
was trained with Halo. Training data must not overlap the eval; the judges test for exact and near duplicates.

## Trajectories

Required for the "best project overall" track. Ours live in `~/.claude/projects/*hackathon-halo*`
(about 125 MB over four folders) and `~/.codex/sessions/`. Copy only the Halo sessions, run
`trufflehog filesystem ./trajectories` and redact (the `.env`, HF and AWS tokens may appear),
`tar -czf trajectories.tar.gz trajectories/`, upload to a public HF repo, put the URL in `trajectories`.
Keep `cleanupPeriodDays` off `0` in Claude Code settings.

## State on Dec 13

- All five `ft-*` branches have `writeup` and `finetune.post` set; every result, checkpoint, dataset and
  eval field is empty and `final_review: false`.
- The `finetune.post` line in each `ft-*` manifest has the next comment line glued on
  (`..."# -----`). PyYAML parses it, but restore the line break.
- `agents` lists only Codex; add Claude Code. `trajectories` is empty.
- `ft-mistral` lists `modal`, `openrouter`, `nebius` in `partner_tracks`: keep only those described in
  section 6 and in the writeup.

## Order of work

1. Fix the `post:` line and `agents` on all five branches; push to `origin`.
2. Pick the track nearest a measured result. Run base vs trained, publish model and dataset with cards,
   fill the manifest and `SUBMISSION.md`, run the reproduce command from a fresh clone.
3. Scrub and upload trajectories; link them on every entered branch.
4. Update the writeup with results and Platforms used.
5. Set `final_review: true` on that branch, push to `origin` and `public` hours before the cutoff,
   confirm both tips match.
6. Repeat 2–5 for any other track measured in time; the rest stay drafts with `final_review: false`.

## Final checklist

- [ ] Uses Halo
- [ ] Manifest and `SUBMISSION.md` complete, exact template keys, `final_review: true`
- [ ] Writeup public, names the team lead, has Platforms used
- [ ] X post up, in `finetune.post`
- [ ] Public fork holds the final code, matching the private repo
- [ ] HF model and datasets public, cards mention the competition and Halo
- [ ] Reproduce command works from a clean checkout
- [ ] Trajectories attached, secrets removed
- [ ] Collaborators are exactly the team (at most 4 committers)
- [ ] No secrets in the repo or its history
- [ ] Pushed before Dec 14, 7:59 AM UTC
