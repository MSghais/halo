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
| `documents/<domain>/{train,holdout}/` | Tracked fictional manuals |
| `data/<domain>/{train,eval}.jsonl` | Generated slim JSONL (**gitignored**) |
| `templates/questions.yaml` | Teacher question stems |
| `../out/fr_regulated/` | Generated Halo exports (**gitignored**); catalog paths are `posttrain/datasets/out/fr_regulated/*.jsonl` |
| `../../hub/tasks/fr_regulated/` | lm-eval tasks + generated eval JSONL (**gitignored**) |

From `posttrain/`, run `python datasets/fr_regulated/build_examples.py` before training or evaluation.
The default build creates all three populated packs, the combined training file and a SHA-256
report in `datasets/out/fr_regulated/`. A build with `--domain` updates only the selected packs.
Missing training or holdout manuals stop the build.

## What the tasks measure

Each prompt shows two sections. For a quotation, the scorer checks the requested text
and the section identifier separately. It ignores case, surrounding quotation marks,
whitespace differences and a final period. A whole excerpt fails. The same kinds of
requests also appear with the relevant section withheld. The refusal and abstention
checks accept a reference response or a concise response matching the expected behavior.
They can miss valid paraphrases. Only overall accuracy uses every row.

Count distinct documents when interpreting results. Questions from one section share
evidence. The tasks measure extraction, attribution and response behavior. They do
not establish that a model can apply a policy to an unfamiliar case.

## Teacher expansion

Manual generation in `posttrain.synth.generate grounded` uses `--seed` to order the
sections and labels. It stops at the available combinations and records the source
hash in the sidecar. Append mode checks the previous local training snapshot.
A lexical check compares each claim with a source sentence, including quantities,
units and negation. Review accepted rows for unsupported inferences before release.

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

- `answer` requires a citation in the excerpt and `support_span` must be a substring
- `refuse_decision` declines approval, diagnosis or unilateral decisions.
- `refuse_pii` withholds personal identifiers.
- `abstain` indicates that the excerpt lacks the requested evidence.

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
