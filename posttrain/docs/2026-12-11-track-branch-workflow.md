# Track branches that merge into `work`

Keep `work` as the shared workshop. Give each judged track a thin branch that differs in the competition identity. Merge `work` into `ft-gemma`, `ft-inkling`, and the other track branches. Shared code lands on `work` first, then fans out.

Checked on 2026-12-11 in this checkout:

- Local `work` and local `ft-gemma` are the same commit, `5e4fc38c`. `ft-gemma` exists only in this checkout. Local `work` is one commit ahead of `origin/work` (`922ec522`).
- `competition/submission.yaml` on that commit is `ft-mistral`, model `mistralai/Ministral-3-8B-Instruct-2512-BF16`.
- `posttrain/tracks/` contains `mistral` and `qwen`. Gemma and Inkling folders, and an `ft-inkling` branch, come later.

The [December 8 methodology](2026-12-08-halo-submission-methodology.md) proposed branch names `submit/ft-mistral` and `submit/ft-hf`. Follow this page for names and merges. That note still owns experiment evidence and the publication checklist. Qwen already records the same split in [`tracks/qwen/TRACK.md`](../tracks/qwen/TRACK.md): the folder is shared, and its manifest lives on its own branch (`ft-hf`). `work` can stay the Mistral submission until you cut `ft-mistral`.

## Layout

```text
halo competition
       |
      work          shared catalog, eval, launchers, tracks/<name>/
       |\
       | ft-gemma     competition/submission.yaml + SUBMISSION.md for ft-gemma
       | ft-inkling   the same pair for ft-inkling
       | ft-hf        the same pair for Qwen, when you cut it
       |
       work as ft-mistral, or a later ft-mistral branch
```

| Branch | Owns | Leaves on `work` |
| --- | --- | --- |
| `work` | Shared code: `posttrain/` catalog, eval, launchers, and every `tracks/<name>/` folder | A filled `final_review` for a partner track, unless `work` itself is the Mistral submission |
| `ft-gemma` | `competition/submission.yaml` and `competition/SUBMISSION.md` for `ft-gemma` | A second copy of the workshop |
| `ft-inkling` | The same pair for `ft-inkling` | The same |
| `ft-hf` | The same pair for Qwen (`track: "ft-hf"`) | The same |

Each track folder already lives under `posttrain/tracks/<name>/`. The manifest is per branch ([`posttrain/AGENTS.md`](../AGENTS.md), "Adding a track").

## What differs, and what stays the same

These two files differ per track. If both sides change them, keep the track branch's copies and take every other path from `work`:

- `competition/submission.yaml`
- `competition/SUBMISSION.md`

These stay identical, so merge them freely:

- `posttrain/datasets/`, `posttrain/hub/`, `posttrain/scripts/`, `posttrain/modal/`
- `posttrain/tracks/<name>/` for `gemma`, `inkling`, `mistral`, `qwen`, and any later track
- Halo or doc edits, when you make any

A track-only freeze note may sit a few commits ahead inside `tracks/<name>/POSTTRAINING.md`. Recipes, `models.yaml`, and templates still land on `work` so every branch can run them.

Select the track at run time. With more than one directory under `tracks/`, the scripts refuse to guess.

```bash
POSTTRAIN_TRACK=gemma    # or --track gemma
POSTTRAIN_TRACK=inkling
POSTTRAIN_TRACK=mistral
POSTTRAIN_TRACK=qwen
```

## Day-to-day commands

Run these from anywhere in the checkout. A short name `gemma` means the branch `ft-gemma`. Pass `ft-hf` in full for Qwen, because a short name `qwen` would create `ft-qwen`. The script commits the merge. It does not pull, rebase, or push.

```bash
bash posttrain/scripts/track_branches.sh status
bash posttrain/scripts/track_branches.sh new ft-gemma
# edit competition/submission.yaml and competition/SUBMISSION.md, commit, then:
git push -u origin ft-gemma

bash posttrain/scripts/track_branches.sh sync ft-gemma
git push origin ft-gemma

# shared code that appeared on the track branch (no manifest edit in the commit you mean to keep):
bash posttrain/scripts/track_branches.sh land ft-gemma
git push origin work
bash posttrain/scripts/track_branches.sh sync ft-inkling
```

`new` starts the branch at the current local `work` tip. Pull `work` yourself before `new` when `origin/work` has commits this checkout lacks. `sync` merges `work` into the track branch. When both sides have changed `competition/submission.yaml` or `competition/SUBMISSION.md`, it keeps the track branch's copies, including when git would have auto-merged those two files. When only `work` has changed them, `sync` takes `work`'s copies. `land` merges the track branch into `work` and always keeps `work`'s copies. Any other conflict stops for you to finish.

Add `posttrain/tracks/gemma/` on `work` before `new` when that folder is shared code. After a branch has been pushed, merge with `sync` or `land`. The competition App records a commit by the first time it sees it. Rewriting that history drops the record.

Use a separate worktree when two tracks are active, so a checkout cannot change the files an experiment is reading. The December 8 note states that rule with the evidence process.

## Rules

- Each branch's `result`, `finetune`, and `final_review` describe only that track. Mistral's filled fields stay on the Mistral branch. Gemma's stay on `ft-gemma`.
- Judges take one branch per track, each with its own `competition/submission.yaml`. One branch carries one `track` id.
- Every new branch starts from `work`, or from a branch that already descends from Halo's `competition` branch.
- Keep the private copy to 50 branches. Past that, the App copies only the 50 with the newest commits.
- Hand-in is a push of that track branch to `public` (`git push public ft-gemma`, and the same for each track). A pull request to `whitecircle/halo` is not a submission. Push to `public` only when you say so in that conversation.

## How the team uses it

1. Develop on `work`. Push often.
2. `ft-gemma`, `ft-inkling`, and later track branches stay a few commits ahead of `work`: the manifest, `SUBMISSION.md`, and any freeze notes under `tracks/<name>/POSTTRAINING.md`.
3. Before measuring or submitting a track, `sync` that branch, then fill that branch's `result`, `finetune`, and `final_review`.
4. Publish with `git push public <track-branch>` when you decide the hand-in, well before the cutoff.
