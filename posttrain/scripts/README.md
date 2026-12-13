# Scripts

| Script | Role |
| --- | --- |
| [`launch_halo.py`](launch_halo.py) | Print the `halo launch` argv Modal would run (no GPU). |
| [`local_sft.py`](local_sft.py) | **Not Halo.** Local template + train/test dataset check; optional 4-bit LoRA on a 4–8 GB GPU. |
| [`compose_config.py`](compose_config.py) | Student × domain YAML composer. |
| [`../datasets/list_catalog.py`](../datasets/list_catalog.py) | List domains / `halo_ready` catalog entries. |
| [`../datasets/validate.py`](../datasets/validate.py) | CPU Halo data checks (before Modal). |
| [`../datasets/convert.py`](../datasets/convert.py) | alpaca / MetaMath / GSM8K / medicine MCQ → messages JSONL. |
| [`../datasets/prepare.py`](../datasets/prepare.py) | Convert a non-ready domain, drop eval overlap, publish Hub datasets. |
| [`build_model_card.py`](build_model_card.py) | Run meta + config + eval JSON → Hub `README.md` with `model-index` ([`../hub/README.md`](../hub/README.md)). |
| [`select_rows.py`](select_rows.py) | Freeze the eval rows that separate reference models (`select`), then score base vs tuned on all rows and on each selection side by side (`compare`). CPU only, reads saved `samples_*.jsonl`. |
| [`track_branches.sh`](track_branches.sh) | Create `ft-*` branches and merge them with `work` without mixing competition manifests. |
| *(prune — not yet)* | Deterministic depth prune only after path check passes. |

Halo stays external (Modal ECR image). Optional `uv sync --group halo` installs `whitehalo`
for mount-aware `--dry-run` only. Do not `pip install` the Halo training stack here.
See [`../COMMANDS.md`](../COMMANDS.md) § Preflight ladder. After local checks: Modal
`::parse_config` (CPU parser) then `::dry_run` (argv) then `::launch`.

```bash
# argv only (no Halo install)
python scripts/launch_halo.py \
  --method sft --config path_smoke_gemma4_lora.yaml --max-steps 10 --dry-run

# local stand-in (from posttrain/)
uv sync --group local
uv run --group local python scripts/local_sft.py \
  --config sft_path_check_minicpm.yaml --template-only
# 4-bit LoRA needs the local-gpu group (CUDA torch)
uv sync --group local --group local-gpu
uv run --group local --group local-gpu python scripts/local_sft.py \
  --config sft_path_check_minicpm.yaml --steps 10 --max-length 384 --load-4bit
# step loss + test loss before/after land in trackio-halo
TRACKIO_DIR=trackio-halo uv run --group local trackio show --project halo-competition-local
```

`local_sft.py` reads the checkout-relative `chat_template: posttrain/tracks/mistral/configs/templates/...`
from this checkout, so Ministral Base jinja can be checked on the laptop. A green
local LoRA run does **not** prove Halo accepts the YAML — still `modal …::parse_config`,
`::dry_run`, then a short `::launch`.

Do not add the prune script until both of these are false:

1. Track Rules still unknown or exclude derivatives ([`../tracks/mistral/TRACK.md`](../tracks/mistral/TRACK.md)).
2. Path check failed on the VLM wrapper **and** on an extracted text-tower causal LM.

When written: block-importance metric, seeded, perplexity before/after on a held-out shard,
depth only for the first day. Script + seed are part of the rerun artifact.
