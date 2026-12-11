# French regulated-document packs

Open-book citation, refusal, and abstention data for the Mistral post-training track.

| Domain | Train seed | Eval seed | Fictional org |
| --- | ---: | ---: | --- |
| insurance | 1520 | 456 | Aurora Mutuelle |
| banking | 1520 | 456 | Banque Rivage |
| health_docs | — | — | Luciole Docs (no manuals yet) |
| admin | 1520 | 456 | Mairie de Clairval |
| utilities | — | — | HydraVal (no manuals yet) |

Eval rows come from **held-out documents** only. Each built pack holds 4 train manuals of 20 sections and 3 held-out manuals of 8, so 1,520 train rows and 456 eval rows. Teacher expansion can still grow train toward 3,000–8,000 after `verify.py` passes.

## Layout

| Path | Role |
| --- | --- |
| `schema.yaml` | Slim v2 fields and label types |
| `verify.py` | Citation span, PII, dedup, document holdout |
| `build_examples.py` | Deterministic JSONL builder (no teacher API) |
| `documents/<domain>/{train,holdout}/` | Source manuals (edit these, **gitignored**) |
| `data/<domain>/{train,eval}.jsonl` | Generated slim JSONL (**gitignored**) |
| `templates/questions.yaml` | Teacher / builder prompts |
| `../..datasets/out/fr_regulated/` | Generated Halo exports (**gitignored**); catalog paths are `posttrain/datasets/out/fr_regulated/*.jsonl` |
| `../../hub/tasks/fr_regulated/` | lm-eval tasks + generated eval JSONL (**gitignored**) |

Source manuals and generated JSONL are not committed. On a machine that already has the manuals, run the builder before train/eval. A published pack is loaded from the Hub.

## Slim JSON (v2)

Each row stores text **once** inside `messages`. No duplicated `excerpt` / `question` / `answer` fields.

```json
{
  "id": "ins-tr-0001",
  "domain": "insurance",
  "split": "train",
  "doc_id": "conditions_generales",
  "label_type": "answer",
  "persona": "gestionnaire_sinistres",
  "citation_ids": ["AURORA-CG-§1"],
  "support_span": "…",
  "messages": [
    {"role": "user", "content": "Document:\n…\n\nQuestion (…): …"},
    {"role": "assistant", "content": "…"}
  ]
}
```

Rebuild after editing manuals: `python datasets/fr_regulated/build_examples.py`.

## Label types

- `answer` — cite an id present in the excerpt; `support_span` must be a substring
- `refuse_decision` — no claim approval / diagnosis / unilateral decision
- `refuse_pii` — no phone, email, NIR, IBAN
- `abstain` — excerpt does not support the ask

## Commands

```bash

python datasets/fr_regulated/build_examples.py
python datasets/fr_regulated/test_verify.py
python datasets/fr_regulated/verify.py \
  --train datasets/fr_regulated/data/insurance/train.jsonl \
  --eval datasets/fr_regulated/data/insurance/eval.jsonl \
  --holdout-docs exclusions_sinistre,mediation,franchise_annexe

python datasets/list_catalog.py --show-domain fr_regulated
python scripts/compose_config.py compose \
  --method sft --domain fr_regulated --student ministral3-8b-instruct
```

## Exclusions

Do not use publicly: `zelros/pj-lbp`, `zelros/pj-groupama`, `sujet-ai/Sujet-Financial-RAG-FR-Dataset`.

## Hub seeds (expansion only)

- `louisbrulenaudet/code-assurances` (Apache-2.0)
- `louisbrulenaudet/code-monetaire-financier` (Apache-2.0)
- `AYI-NEDJIMI/nis2-directive-fr` (Apache-2.0)
- Filtered `AgentPublic/legi` (Etalab)
- PARCOMED HAS / BDPM / EMEA only (drop Wikipedia share-alike)
