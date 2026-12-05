# How to submit: Halo competition

Read: 2026-12-02 from the organisers' Notion page
[How to submit](https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8).
The page renders client-side; it was read through Notion's public JSON API
(`/api/v3/loadCachedPageChunkV2`). Re-check it before the cutoff, since organisers may edit it.

## Deadline

| Timezone | Cutoff |
| --- | --- |
| CET | **Dec 10, 11:59 PM** |
| UTC | Dec 10, 10:59 PM |
| ET (New York) | Dec 10, 5:59 PM |
| PT (San Francisco) | Dec 10, 2:59 PM |

No commit after the cutoff is judged. Judging runs Dec 11–17 (organisers may contact you on Discord or
email); winners are announced Dec 18 and have 14 days to verify ID and send tax/payment details.

## Consequence for this repo

The submission is **the code in your public fork of `whitecircle/halo`** at the cutoff, on a branch that
starts from Halo's `competition` branch. This repo (`MSghais/halo-competition`) is standalone, not a
Halo fork, so it cannot be submitted as-is. Its contents must move into the private repo that
`setup.sh` creates. The steps are in the plan
[`.cursor/plans/submission_setup_5b8d1e27.plan.md`](../.cursor/plans/submission_setup_5b8d1e27.plan.md).

## 1. Set up (once)

```bash
curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o setup.sh
bash setup.sh
```

The script asks before acting and is safe to re-run. It:

- forks Halo into your GitHub account as a **public** repo (required: you submit through it);
- creates a **private** repo with Halo's history;
- clones the private repo locally on branch `work`, with `base_commit` filled in
  `competition/submission.yaml`.

Then install the White Circle **GitHub App on both repos** (the script opens the page with both
selected). On a team, only the team lead runs setup and adds teammates as collaborators on the private
repo; at most 4 people may ever have committed.

## 2. Work in the private repo

- Any branch works; separate unrelated tracks into separate branches, each with its own
  `competition/submission.yaml`.
- The App logs every pushed branch (50 most recent) about every 30 minutes and once at the cutoff. The
  logs decide who had a method first, so **push as you go**.
- Keep the private repo private until results are out. Pushing to the public fork before the final
  submission is optional, but the fork must exist.

## 3. Repo constraints checked at judging

- Work is on a branch that starts from `competition`.
- The App is installed on the public fork.
- `base_commit` is a Halo `competition` commit (40 lowercase hex), not your own.
- **No file over 10 MB**; changed files under **100 MB in total, history included**. Do not commit
  checkpoints or datasets; link to them.
- **No symlinks, no git submodules, no vendored repo with its own `.git`.** Leave Halo's
  `.claude/skills` and `.agents/skills` as they are.
- No secrets anywhere, including commit history.

## 4. Manifest: `competition/submission.yaml`

| Field | Content |
| --- | --- |
| `track` | Track ID, e.g. `opt-gemma`, `ft-gpt-oss` (Mistral post-training ID: confirm, likely `ft-mistral`) |
| what you changed | Short description |
| `result` | The result obtained |
| reproduce command | One command that reproduces the result from a clean checkout |
| `base_commit` | Halo commit the work starts from (filled by setup) |
| `writeup` | Public URL of the writeup |
| `finetune.post` / `optimization.post` | X post URL (required on post-training tracks) |
| `trajectories` | HF URL of the trajectories archive, or a repo path if under 10 MB |
| `builds_on` | Others' published work you reused |
| `partner_tracks` | Any of `modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`, `lovable`, `white-circle`; describe each in section 6 (partner) |
| `final_review` | `true` on the submission to judge |

`competition/SUBMISSION.md` is filled in alongside it.

## 5. Final submission (before the cutoff)

1. Complete `submission.yaml` and `SUBMISSION.md`, set `final_review: true`.
2. Publish the writeup on a Hugging Face Space or Lovable, readable without sign-in; put the URL in
   `writeup`. It can still be updated until the end of the competition.
3. Post on X with a link to the writeup; URL in `finetune.post`.
4. Push the final code to the public fork. It must match the latest private-repo code or it is flagged.
   If the fork is empty, the latest private-repo commit is judged from the logs, with **no writeup points**.
5. Make the HF model and datasets public, and state on them that they are for the White Circle Halo
   competition and trained with [Halo](https://github.com/whitecircle/halo).

## Writeup contents

No AI slop. Cover:

1. What and why: base model, task, why it matters.
2. Method: Halo method, reward design, key settings.
3. Results: before/after numbers, chosen benchmarks and why, real applications tried.
4. Reproduction: commands and configs.
5. Third-party materials: every model and dataset, with versions.
6. Team lead: `@github-handle`.
7. **Platforms used**: every platform and what it did. Undisclosed platforms can't count toward
   partner tracks. Example:

```markdown
## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Trained the model: SFT on 1×H100, ~N hours |
| HuggingFace | Hosted the datasets and the model |
```

## Trajectories

Required for tracks that judge how you worked with agents (e.g. best overall). Without them the
submission is still recorded but excluded from those tracks.

- Claude Code: `~/.claude/projects/<project-path>/` (`.jsonl` per session plus subagent files). For this
  workshop: `~/.claude/projects/-home-msg-encrypted-Documents-dev-hackathon-halo-competition/`; the new
  private-repo clone gets its own folder. Submit only sessions for this submission.
- Cursor: stored in `state.vscdb`; Cursor's own export drops tool calls, so use an exporter such as
  `cursor-helper export-chat <project> --format json`.
- Do **not** set Claude Code `cleanupPeriodDays` to 0.

Then:

```bash
trufflehog filesystem ./trajectories   # redact or delete findings
tar -czf trajectories.tar.gz trajectories/
```

Upload to an HF repo that is public by the final submission and put its `https://huggingface.co/` URL in
`trajectories` (an archive under 10 MB may be committed instead).

## Rules

- It must use Halo. No Halo, no prizes.
- Credit reused work in `builds_on`; heavily repeating another team's earlier method scores 0.
- No prompt injection aimed at reviewer agents: automatic disqualification, no appeal.
- Public code and public writeup are strict prize conditions; winners pass an ID check.

## How fine-tunes are judged

Organisers rerun your eval, test on fresh items, check for contamination and review your data, then
score result, usefulness, data and evals, and the writeup.

## Licensing

- Changes to Halo itself: [Halo License](https://github.com/whitecircle/halo/blob/competition/LICENSE).
- Separate code and artifacts (training scripts, data pipelines, trajectories, datasets, evals): Apache-2.0.
- Trained models follow the base model's license (a Ministral fine-tune follows Mistral's).
- Credit all third-party data and models with versions and follow their licenses and API terms.
- Entrants let White Circle and the track partner rerun and publish results. See
  [Competition Terms §6](https://whitecircle.com/halo/competition/terms.md).

## Final checklist

- [ ] Uses Halo.
- [ ] `competition/submission.yaml` and `competition/SUBMISSION.md` complete, `final_review: true`.
- [ ] Writeup public (HF Space or Lovable), no sign-in, names team lead, has "Platforms used".
- [ ] X post up and linked in `finetune.post`.
- [ ] Final code and manifest in the public fork, matching the private repo.
- [ ] HF model and datasets public.
- [ ] Reproduce command works from a clean checkout.
- [ ] Trajectories attached, secrets removed.
- [ ] Private-repo collaborators are exactly the team, at most 4 committers.
- [ ] No secrets in repo or history.
- [ ] Everything pushed before the cutoff.
