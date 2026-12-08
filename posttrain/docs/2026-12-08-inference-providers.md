# OpenAI-compatible inference providers

**Date:** 2026-12-08  
**Status:** Implemented in [providers/](../providers/) and covered by [tests/test_providers.py](../tests/test_providers.py) against a local fake endpoint. No live call to a provider was made while writing this note.

One package reaches OpenAI, Baseten, Nebius and OpenRouter through the chat-completions API. The LLM judge ([hub/tasks/aa_intelligence/utils.py](../hub/tasks/aa_intelligence/utils.py)) and the synthetic-data teachers ([synth/teachers.py](../synth/teachers.py)) use it. Judge cost estimates are in [the AA cost note](2026-12-06-aa-benchmark-cost-estimation.md).

## Providers

The rows live in [providers/providers.yaml](../providers/providers.yaml).

| Provider | Base URL | Default model | Key variable |
| --- | --- | --- | --- |
| `openai` | `https://api.openai.com/v1` | none | `OPENAI_API_KEY` |
| `baseten` | `https://inference.baseten.co/v1` | `deepseek-ai/DeepSeek-V4-Pro` | `BASETEN_API_KEY` |
| `nebius` | `https://api.tokenfactory.nebius.com/v1` | `deepseek-ai/DeepSeek-V3` | `NEBIUS_API_KEY` |
| `openrouter` | `https://openrouter.ai/api/v1` | none | `OPENROUTER_API_KEY` |

`openrouter` adds an `extra_body` to every request: `data_collection: deny` and `require_parameters: true`.

The URLs and DeepSeek ids come from provider documentation, not from a live model list. Confirm the id and its price before a full run.

## Keys

Copy [.env.example](../.env.example) to `.env` and fill the keys you use. `.gitignore` excludes `.env` and `.env.*` and keeps `.env.example` tracked. The package reads the process environment and does not load `.env` itself:

```bash
set -a; source .env; set +a
```

Modal evaluations read the secret `llm-judge`, not `.env`.

## Using the client

```python
from posttrain.providers import ChatClient, resolve_endpoint

client = ChatClient(resolve_endpoint("nebius"))
text = client.complete("Reply with OK.", max_tokens=8, temperature=0.0)
print(text, client.usage)
```

Run it from the repo root, so that `posttrain` is importable.

- `resolve_endpoint(provider, model=, base_url=, api_key=)` fills what you leave out from the row. It raises `ValueError` for an unknown provider, a missing model or a missing key.
- `complete` takes a string or a chat message list. It also takes `response_format`, `reasoning_effort`, `temperature` and `max_tokens`, each sent only when given.
- It retries 429, 5xx and network errors with backoff, up to 30 attempts with a 600 s timeout each. Any other 4xx raises at once.
- `usage` counts calls, retries and the provider-reported `prompt_tokens` and `completion_tokens` for that client. A request that failed or timed out adds no tokens here, even if the provider billed it, so check the total against the billing page.

## Configuring the judge

| Variable | Meaning | Default |
| --- | --- | --- |
| `JUDGE_PROVIDER` | row in `providers.yaml` | `openai` |
| `JUDGE_MODEL` | model id | the row's default |
| `JUDGE_API_KEY` | key | the row's key variable |
| `JUDGE_BASE_URL` | endpoint root | the row's URL |
| `JUDGE_REASONING_EFFORT` | sent as `reasoning_effort` | not sent |
| `JUDGE_MAX_CONCURRENCY` | parallel judge calls | 16 |

For DeepSeek on Nebius, the secret needs:

```
JUDGE_PROVIDER=nebius
NEBIUS_API_KEY=<key>
```

The judge logs its usage after each batch it grades.

## Adding a provider

Add a row with `base_url`, `model` (or `null`), `api_key_env` and an optional `extra_body`. Add the key variable to `.env.example`.

## Check before a full run

1. Run `--limit 5` on `hle_diamond`. The HLE judge sends a strict `json_schema` response format, which a provider may reject for a given model.
2. Use a judge that returns its answer in `content`. When `content` is empty, `complete` returns the reasoning text instead. The Omniscience grader reads the first character as the grade, so reasoning text that starts with A, B, C or D is scored as that grade without an error.
3. Keep one judge for every run you compare. A different judge model changes the scores.
