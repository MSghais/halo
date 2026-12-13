# Nemotron post-training — track pins

**Status (2026-12-13):** shared folder on `work`; the `ft-nemotron` manifest lives on its own branch
(`bash posttrain/scripts/track_branches.sh new ft-nemotron`). No GPU run yet: configs, data and eval specs are
checked on CPU only.

| Field | Value | Source |
| --- | --- | --- |
| Track id | `ft-nemotron` | [`track.yaml`](track.yaml) |
| Student | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`nemotron-3.5-lightning`) | [`models.yaml`](models.yaml) |
| SFT recipe | Halo `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml`: EP8, LoRA r32 on attention, Mamba and experts, experts folded at save | Halo's run: 20 steps on 8× H200, 55.6 GiB reserved on rank 0 |
| GPUs | 1× H200 by default (`expert_parallel_size: 1`, 32 accumulation steps), image `hopper-1.3.1`; `--gpus 2` or `--gpus 8` spreads the experts and keeps 32 rows a step | `models.yaml`; `ep4` on an 8-GPU node is refused by Halo's single-domain rule |
| Sequence | `max_length` 2048, unpacked (compose's workshop schedule over the recipe) | |
| Offline GRPO | [`configs/templates/grpo_offline_base.yaml`](configs/templates/grpo_offline_base.yaml), EP8 LoRA | Halo's GSM8K recipe |
| KTO / DPO | not wired: Halo runs them on this family only as a full fine-tune with `precompute_ref_log_probs` | `agent-docs/models/nemotron-h.md` |

## Domains

| Domain | Train | Eval (lm-eval) | Prepare |
| --- | --- | --- | --- |
| `finance` | NVIDIA SEC-filing document-grounded QA; held-out documents removed by `finance_filings_split` | `finance_filings` (primary) | `prepare.py --domain finance` or `datasets/finance_filings.py` |
| `accounting` | Finance-Instruct-500k, rows ≤ 6,000 chars, MMLU accounting/economics test items dropped | `mmlu_professional_accounting` only | `prepare.py --domain accounting` |
| `admin` | French public-administration open-book pack (local JSONL) | `admin_fr` + six FrenchBench tasks (chat on for `admin_fr` only) | none |
| `back_office` | finance + accounting + admin files above, concatenated (about 80% accounting) | `finance_filings`, `admin_fr`, FrenchBench guard | run the finance and accounting prepares first |
| `general_worker` | synth workplace tool traces only (`--data synth`) | CoworkerBench (Harbor, `agent_eval_app.py`) | `python -m posttrain.synth.generate tool_trace --domain general_worker` |

## Commands

Run from `posttrain/`. `--limit` caps the rows streamed, before the length filter.

```bash
uv run --group local python datasets/prepare.py --domain finance --limit 0
uv run --group local python datasets/prepare.py --domain accounting --limit 20000
uv run python scripts/compose_config.py --track nemotron compose \
  --method sft --domain finance --student nemotron-3.5-lightning
```

Compose prints the launch line for its `--gpus` (default 1). For more GPUs, pass `--gpus N` to compose or to `modal-commands.sh`:

```text
# Checkout, from the repo root on an 8-GPU node (compose with --gpus 8 first):
#   whitehalo shell --scratch <large-disk> -- \
#     halo launch sft posttrain/tracks/nemotron/configs/generated/nemotron-3.5-lightning__finance__sft__lora.yaml -n 8 -- \
#       --max_steps=10 --report_to=none
# Modal, one H200 (default):
#   STUDENT=nemotron-3.5-lightning bash modal-commands.sh train --track nemotron --domain finance --steps 10
# Modal, eight H200 (multi-GPU is untested on Modal; path-check first):
#   STUDENT=nemotron-3.5-lightning bash modal-commands.sh train --track nemotron --domain finance --steps 10 --gpus 8
```
