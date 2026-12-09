# Modal + Halo post-training: submission readiness audit (ft-mistral)

Written 2026-12-09 against branch `work` (base `f08583f6`, competition tip `d1828363`). The rules
are root `AGENTS.md`, the competition branch's `README.md` and `competition/submission.yaml`. The
[Competition Terms](https://whitecircle.com/halo/competition/terms.md) override all three.

**Deadline update:** the cutoff is now **Dec 13, 11:59 PM PT (Dec 14, 07:59 UTC)**. Judging runs
Dec 14–20 and winners are announced Dec 21. The Dec 10 dates in
`2026-12-02-how-to-submit.md` and in this branch's copy of the rules are out of date.

## 1. Brainstorm: what "ready" means

A post-training submission is judged on five things:

1. **Halo trains it.** The training runs through `halo launch` on the public image, and the
   judges can retrain from the recipe.
2. **A before/after number.** One eval command scores the base model and the trained one. The
   judges rerun it with 3 seeds and compare against our numbers.
3. **No train/eval overlap.** The judges check for exact and near duplicates, test on fresh items
   and run a general regression check.
4. **Everything public by the cutoff:** code and configs in the public fork, model and datasets
   on HF (cards name the White Circle Halo Competition), a writeup on an HF Space or Lovable, and
   an X post.
5. **A manifest that parses**, with exactly the template's keys, plus a matching `SUBMISSION.md`.

Modal is how we get there, not part of the deliverable. The judges rerun on the Halo image on
one node, with no Modal account and no tokens. Anything that only works inside our Modal apps has
to be turned into something that runs in the plain image.

Questions considered:
- Does the image's Halo (1.3.0) train our model, or do we need the branch's Halo? → It does
  (see §2).
- Does the eval run where the judges run it? → Not today (gap G1).
- Is the training data reachable by the judges? → Not for local JSONL (gap G3).
- Is contamination checked for every training source, or only for converted ones? → Only
  converted ones (gap G4).
- Is there a real result yet? → No. The one experiment we ran was a smoke test (gap G2).
- Are secrets kept out of git and out of Modal images? → Out of git yes; out of Modal images no
  (gap G5).
- Do we want to enter partner best-use tracks (Modal, OpenRouter)? → Open question (§5).

## 2. What is already verified

| Check | Evidence |
| --- | --- |
| Competition setup | Every check in `AGENTS.md` step 1 passes. `origin` is `MSghais/halo-private` (PRIVATE), `halo` is `whitecircle/halo`, `public` is `MSghais/halo`. `base_commit` is valid and in `halo/competition`, and `HEAD` descends from it. |
| Acknowledgment and track | `SUBMISSION.md` Acknowledgment is filled in (@MSghais, 2026-12-05). `track: "ft-mistral"`, `extra.model: "mistralai/Ministral-3-8B-Instruct-2512-BF16"`. |
| Model supported by the image's Halo | `v1.3.0` lists `ministral3` in the compatibility matrix and ships `examples/sft/ministral3/*`. The branch changes only `posttrain/` and `competition/`, not `halo/`, so running the image's Halo instead of the checkout changes nothing for this track. |
| Modal account | Modal CLI 1.6.4, profile `founder-46161`. Secret `huggingface` exists. Volumes `hf-cache` and `halo-competition-runs` exist. |
| Config parses under Halo | On 2026-12-08, `modal run modal/halo_app.py::parse_config --method sft --config sft_math_ministral3_8b_instruct.yaml` passed Halo's own config parser (`SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments`). |
| Full pipeline ran on H100 | Experiment `mistral-20261205T223920Z-9885950b` ran baseline eval, 100 SFT steps (exit 0, 211 s) and the trained eval. GSM8K: strict-match 0.46 → 0.80, flexible-extract 0.74 → 0.86. This was **50 items and 1 seed, a smoke test and not a result.** Its config had `eval_strategy: "no"`, so there is no held-out loss and the compare stage never ran. |
| Workshop tests | From the repo root with `PYTHONPATH=$PWD`: 164 passed, 1 failed. The failure is `test_small_train_memory`, a torch re-import in the host venv that does not touch Modal. Plain `uv run pytest` inside `posttrain/` fails to collect with `No module named 'posttrain'`. |
| Repository limits | No token pattern in the branch diff, the staged changes or the history. No changed file over 10 MB; 7.3 MB of blobs since base. `.env` files are gitignored. |

## 3. Gaps, in order of what blocks a valid submission

### G1 — The eval command doesn't run where the judges run it (blocker)

`finetune.eval_command` must be ONE command that the judges run on the base model and on ours,
with 3 seeds. Today scoring happens only inside `release_app.py::_evaluate` on Modal. That image
adds `pip_install("lm-eval[ifeval]>=0.4.9,<0.5")`, and lm-eval is not in Halo's `uv.lock`. The
rerun rules say it "installs nothing" and "needs no token".

Fix options (pick one):
- **a.** Move `_evaluate` into a plain module, e.g. `python -m posttrain.hub.evaluate --model <id|path> --seed N`.
  It has to run in the Halo image on one GPU, and handle the Ministral 3 `mistral3` composite
  through the existing `_ensure_mistral3_lm`. Then ask halo@whitecircle.ai whether the eval
  command may install lm-eval. If not, vendor a minimal scorer.
- **b.** Use Halo's own `scripts/environments/inference/eval_env.py` (in the image, takes `--seed`)
  against a vLLM server of the base model and the adapter
  (`agent-docs/training-methods/async-grpo/evaluation.md`). This needs no install, but it needs
  a vLLM server next to it, so the "one command" has to start one. That is more moving parts.

Recommendation: **a**, and email the organizers the install question today. The command must
also accept the base model and our HF checkpoint by Hub ID, and read eval data from a public HF
dataset (`finetune.eval_data`).

### G2 — No measured result (blocker)

`result.*` and `finetune.*` are empty. To fill them:
- Freeze one domain and one eval spec. Use a new `tracks/mistral/evals/<domain>-final.yaml`
  with `limit: 0`, 3 distinct seeds, and a held-out test split kept separate from the items used
  to tune the recipe.
- Use a config with `eval_on_start: true`. Current templates already set it; the Dec 5 run used
  an older text. Run `experiment_app.py::run` through `compare` and keep `comparison.json`.
- Record every metric, negative deltas included. `result.seed` is the training seed. Put logs
  under a path listed in `artifacts`, and add them with `git add -f`, because `*.log` is ignored.
- `run.hardware: "H100"`, `run.gpus: 1`, `run.minutes` measured. `run.command` must run on
  `base_commit` too, from a clean checkout, in a few minutes. For this track that is the eval
  command (G1) on the trained checkpoint, or a short training launch. Decide which and ask the
  organizers if unsure.

### G3 — Training data the judges can't reach (blocker for local-data domains)

`sft_fr_regulated_ministral3_8b_instruct.yaml` trains on
`posttrain/datasets/out/fr_regulated/pilot_mix_train.jsonl`. `datasets/out/` and
`datasets/fr_regulated/data/**/*.jsonl` are gitignored, and so is
`hub/tasks/fr_regulated/data/*.jsonl` (its eval). Modal sees them only because `add_local_dir`
uploads the local disk. The judges see nothing.
- Push the exact training mix to a **public** HF dataset, and point `dataset:` in the final
  config at it with a pinned revision (`<repo>@<split>`). Do the same for eval data.
- Cards say "White Circle Halo Competition" and give the license. CC-BY-NC-SA samples stay off
  the Hub (posttrain `AGENTS.md` rule), so check every source's licence before uploading.
- `finetune.dataset_code` points at the builder. `finetune.generated_with` lists every teacher
  or synth model as `"<service>: <model>"` (synth/websearch work, OpenRouter, Nebius and so on).

Hub-only domains (`math` = `open-r1/OpenR1-Math-220k`, `general` = UltraChat + Tulu 3) are
reachable already, but they still need G4.

### G4 — Contamination is checked only for converted sources

`datasets/contamination.py` (exact match + 13-gram, `MIN_COVERAGE` 0.1) runs only in
`convert.py` (`exclude_overlap`) and `small_train/data.py`. A Hub dataset passed straight into a
Halo YAML only goes through `validate.py::check_contamination_exclusion`, which compares dataset
names and not contents. So OpenR1-Math (NuminaMath-derived) against GSM8K, or Tulu 3 against
IFEval or similar, is unchecked.
- Add a step that runs `overlap_report` on the **final training rows** (after Halo's `test_size`
  split, the same rows the config trains on) against every eval set in the final spec. Write its
  report next to the dataset, and drop the hits before uploading (G3).
- Mention the check and its thresholds in the writeup. The judges run their own.

### G5 — `posttrain/.env` gets uploaded into Modal images

`layout.CONTAINER_MOUNT_IGNORE` lists `.venv, runs, docs, resources, .cursor, small_train,
__pycache__, *.pyc` but not `.env`. Every app that mounts `posttrain/` (`halo_app`, `release_app`,
`experiment_app`, `agent_eval_app`) bakes the provider keys into a Modal image layer. They don't
reach git, but they shouldn't be there. Fix: add `".env"` and `".env.*"` to the tuple. This
changes the mount digest, so an in-flight `--resume` of an experiment started before the fix is
refused; start a new experiment afterwards.

### G6 — Manifest and description still empty

Still to fill before `final_review`:

| Field | Needs |
| --- | --- |
| `run.*` | G1/G2 |
| `result.*` | G2, from `comparison.json` only, never rounded in our favour |
| `finetune.checkpoint` | Public HF repo. `halo_app` pushes **private** by default (`HALO_HF_PUBLIC=0`); flip visibility at release, not by hand-pushing |
| `finetune.recipe` / `command` | Final checkout-relative YAML + the `halo launch sft … -n 1` line actually run |
| `finetune.dataset` / `dataset_code` / `generated_with` | G3 |
| `finetune.eval_command` / `eval_data` | G1 |
| `finetune.post` | X post linking the writeup (participant posts it) |
| `writeup` | HF Space or Lovable, public, `Team lead: @MSghais`, "Platforms used" section |
| `agents` | `{name: "Claude Code", model: "claude-opus-5-5"}` + any other agent used (Cursor: `.cursor/` exists) |
| `builds_on` | Ask the participant. Published datasets and recipes reused are named here and in the writeup |
| `trajectories` | Agent sessions, scanned with trufflehog, compressed, >10 MB on HF |
| `partner_tracks` / `partner.*` | See §5 |
| `artifacts` | Log paths (G2) |

Before every push that could be final: the YAML parses, its keys exactly match
`git show FETCH_HEAD:competition/submission.yaml`, types are kept (numbers unquoted, `extra`
values quoted), and `SUBMISSION.md` repeats no number the manifest doesn't hold.

### G7 — Smaller fixes

- `halo_app.py` entry points default to `--config path_smoke_gemma4_lora.yaml`, a Gemma file on
  the Mistral track. Always pass `--config`, or change the default to a Ministral config.
- Workshop tests need `PYTHONPATH=<repo root>`. Document it in `COMMANDS.md` or add
  `pythonpath = [".."]` under `[tool.pytest.ini_options]` so `uv run pytest` works from
  `posttrain/`.
- `launch --nproc` > 1 is marked untested on Modal. Stay at 1× H100 for the 8B LoRA, or test
  before relying on it.
- The `hf-cache` volume dates from June and may be Volumes v1. `human-docs/modal.md` recommends
  `version=2` for many-file checkpoints. Not blocking.
- The image's NGC entrypoint is not cleared (`.entrypoint([])`). Runs work, so leave it.
- Staged but uncommitted work (synth, websearch: 14 files). The competition's GitHub App only
  records pushed commits, so commit and push as work lands.

## 4. Run order on Modal (from `posttrain/`)

```bash
export POSTTRAIN_TRACK=mistral
# 0. Config check (CPU)
uv run modal run modal/halo_app.py::parse_config --method sft --config <final>.yaml
# 1. Smoke: 10 steps, no push
HALO_HF_PUSH=0 uv run modal run modal/halo_app.py::launch --method sft --config <final>.yaml --max-steps 10
# 2. Real experiment: baseline -> train -> trained eval -> compare (3 seeds, limit 0)
uv run modal run --detach modal/experiment_app.py::run \
  --config <final>.yaml --eval-spec tracks/mistral/evals/<domain>-final.yaml
# 3. Release: card + publish (private first; public only on the participant's word)
#    see modal/README.md and hub/README.md
```

Then check, outside Modal: the eval command from G1 runs in the plain image
(`whitehalo shell -- <eval_command>`) on the base model and on the published checkpoint, and
gives the same numbers as `comparison.json` within noise.

## 5. Open questions for the participant

1. **Domain:** which one is the submission (`math`, `general` or `fr_regulated`)? That sets which
   of G3 and G4 apply and which eval is frozen.
2. **Partner tracks:** we used Modal for all GPU work, and OpenRouter, Nebius and Baseten
   providers appear in `providers/`. Enter `modal` (and `openrouter` if it generated data)? Each
   one needs `partner_tracks`, `partner.used` and a "Platforms used" section with what ran there
   and how much.
3. **Eval install rule:** email halo@whitecircle.ai about whether `eval_command` may install
   lm-eval (G1).
4. **`builds_on`:** which published work do we reuse?

## 6. Checklist

- [ ] G5 `.env` excluded from Modal mounts
- [ ] Domain and final eval spec frozen (limit 0, 3 seeds, held-out split)
- [ ] G4 contamination report on the final training rows; hits removed
- [ ] G3 training + eval data public on HF, pinned, cards name the competition, licences checked
- [ ] G2 experiment through `compare`; `comparison.json` + logs committed under `artifacts`
- [ ] G1 eval command runs in the plain Halo image, no Modal, no token
- [ ] Checkpoint public on HF with card
- [ ] Manifest + `SUBMISSION.md` filled, keys checked against the template
- [ ] Writeup public, X post up, trajectories scanned and attached
- [ ] Pushed to `public` (on the participant's word), well before Dec 13, 11:59 PM PT
