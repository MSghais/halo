# Estimating API cost and time for the AA benchmarks that use a judge or an agent

**Date:** 2026-12-06  
**Status:** Estimate before any run. Nothing here was measured on a live run. Each input is marked **measured** (counted from a cached dataset or from this repo's prompt strings), **assumed** (a stated guess), or **unverified** (not checked against the harness). Replace the assumed rows with the usage logged by a `--limit` smoke run.

Which benchmarks need what is declared in [hub/benchmarks.yaml](../hub/benchmarks.yaml) (`judge: true`, `harness:`) and [datasets/catalog.yaml](../datasets/catalog.yaml) (`n_nominal`). The judge client is `_chat` in [hub/tasks/aa_intelligence/utils.py](../hub/tasks/aa_intelligence/utils.py).

## Three separate bills

| Bill | Who pays | Driven by |
| --- | --- | --- |
| Student generation | Modal GPU (`H100`, 4 h function timeout in `release_app.py`) | Items × generated tokens; lm-eval uses the HF backend, not vLLM |
| LLM judge | The `llm-judge` API secret | Judge calls × (template + question + gold + student response) |
| Agent loop | Modal GPU for the student; an API only for a user simulator or a reference-model agent | Tasks × turns, with the context re-sent every turn |

The judge runs inside the GPU function, so the H100 is billed while the judge works.

## Formulas

Judge, per benchmark:

```
input_tokens  = N × (T_template + T_question + T_gold + T_response)
output_tokens = N × (T_verdict + T_hidden_reasoning)
cost          = input_tokens × p_in + output_tokens × p_out
```

Agent loop without prompt caching, per benchmark (`T` turns, `S` first-prompt tokens, `d` tokens a turn adds to the context, `o` tokens the model writes a turn):

```
input_tokens  = tasks × attempts × (T×S + d×T×(T+1)/2)
output_tokens = tasks × attempts × T × o
```

The `T(T+1)/2` term is why agent cost grows with the square of the turn count. Prompt caching cuts the repeated prefix to a cheaper read rate; treat the uncached figure as the ceiling.

## Measured inputs

| Quantity | Value | Source |
| --- | --- | --- |
| AA-Omniscience items | 300 (45–60 per domain) | cached `ArtificialAnalysis/AA-Omniscience-Public-v1.1`, o200k tokenizer |
| Omniscience question / gold answer | 43 / 6 tokens mean (max question 191) | same |
| Omniscience grader template | 1,425 tokens | `OMNISCIENCE_GRADER_TEMPLATE` |
| HLE judge template | 271 tokens | `HLE_JUDGE_PROMPT` |
| Judge output: Omniscience | 1 token (a letter A–D) | grader prompt |
| Judge output: HLE | JSON with `reasoning`, ~150 tokens | `HLE_RESPONSE_FORMAT` |

HLE and HLE-Diamond are gated and not cached here, so their question length is **assumed** at 200 tokens and the gold answer at 10.

## The input that moves cost most: the student's response length

`max_gen_toks` is 16,384. A student that loops until the cap sends 16k tokens into every judge call. The three cases below use 600, 1,500 and 6,000 response tokens for HLE (all **assumed**). For Omniscience the answers are short, so the cases use a fifth of those: 120, 300 and 1,200.

## Judge cost by benchmark

Rates are placeholders, not looked-up prices. Tier A $0.25 / $2, tier B $1 / $5, tier C $3 / $15 per million input / output tokens. Overwrite them with the judge's current price. "Reasoning" adds 1,000 hidden output tokens per call (a judge run with `JUDGE_REASONING_EFFORT`).

| Benchmark | N | Response tokens | A | B | C | C + reasoning |
| --- | --- | --- | --- | --- | --- | --- |
| HLE (text-only) | 2,158 | 600 | $1.2 | $4.0 | $11.9 | $44 |
| | | 1,500 | $1.7 | $5.9 | $17.7 | $50 |
| | | 6,000 | $4.1 | $15.6 | $46.8 | $79 |
| HLE-Diamond | 1,000 | 600 | $0.6 | $1.8 | $5.5 | $20 |
| | | 1,500 | $0.8 | $2.7 | $8.2 | $23 |
| | | 6,000 | $1.9 | $7.2 | $21.7 | $37 |
| AA-Omniscience | 300 | 120 | ~$0.1 | ~$0.5 | ~$1.4 | ~$6 |
| | | 1,200 | $0.2 | $0.8 | $2.4 | ~$7 |
| AA-LCR | 100 | ~1,000 | under $0.5 at any tier | | | |

The `hle_diamond_*` and `aa_omniscience_*` slices are subsets of the full sets. Running a slice and its parent grades the same responses twice; run the parent once and read the slice metrics from it.

AA-LCR is **unverified**: it is not wired, and the judge sees the question, the gold answer and a short response, not the ~100k-token documents. Its large cost is the student's prefill (100 items × ~100k tokens on one H100), which lands in the GPU bill.

## Agent benchmarks

| Benchmark | Tasks | Agent model | API call beyond the student | Wired? |
| --- | --- | --- | --- | --- |
| Terminal-Bench 4.1 | 66 | student (vLLM) | none expected: tests grade it (**unverified**) | no, `agent_eval_app.py` is absent |
| Terminal-Bench Science | 70 | student | none expected (**unverified**) | no |
| AutomationBench (public) | 600 | student | none expected if state assertions grade it (**unverified**) | no |
| AA-Briefcase-Lite | 55 | student (Stirrup harness) | rubric and LLM judges | no |
| τ²-Bench telecom | not in catalog | student | LLM user simulator on every turn | no |
| GDP.pdf | 100 | n/a | LLM judge, per rubric criterion | no, dataset not public |

With a self-hosted student the agent cost is GPU hours, not API dollars. The API cost sits in the judge and the simulator. Illustrative loop sizes for the two with an API in the loop (**assumed**; the uncached formula above, one attempt):

| Benchmark | Assumed loop | Input / output | A | B | C |
| --- | --- | --- | --- | --- | --- |
| τ²-Bench telecom, 114 tasks (**unverified** count) | 30 turns, S 1,500, d 400, o 150 | 26.3M / 0.5M | $7.6 | $28.9 | $86.7 |
| AA-Briefcase-Lite judges, 55 tasks | 25 turns, S 4,000, d 1,500, o 500 | 32.3M / 0.7M | $9.5 | $35.8 | $107.2 |

Treat the Briefcase row as a bound on a judge that re-reads the whole transcript, not as a measurement. Both rows should be re-derived once the harness exists and logs real turn counts.

## Time

| Stage | Estimate | Basis |
| --- | --- | --- |
| Judge calls | `calls ÷ JUDGE_MAX_CONCURRENCY × latency`: 3,458 calls at 16 workers and ~5 s is ~20 min | **assumed** latency; a reasoning judge at 30–60 s is 2–3 h unless the concurrency is raised |
| Student generation | 1.5–4 h for HLE + HLE-Diamond + Omniscience | **assumed**: HF `generate`, batch auto, up to 16k tokens per item; this is the stage that can reach the 4 h timeout |
| Agent loops | tasks × turns × (model latency + sandbox step time) | cannot be set until `agent_eval_app.py` exists |

## How to replace the guesses

1. Run `--limit 50` on `hle_diamond` and `aa_omniscience` (a `--limit > 0` run stays out of the model-index).
2. Read the student's mean response length from the logged samples. That is `T_response`, the largest unknown above.
3. `_chat` discards the API's `usage` field, so the judge's real token counts are not recorded today. Logging `usage.prompt_tokens` and `usage.completion_tokens` per call, summed in the run result, turns this note into a measured figure. That is a code change to `utils.py`, not done here.
4. Multiply the per-item cost from the smoke run by the full `N`. Add the Modal GPU hours for the judge's wall time.
5. Before any agent run, log turns, tokens per turn and sandbox time from three tasks, then re-derive the agent rows.

## Judge providers (added 2026-12-06)

The [providers](../providers/) package holds the OpenAI-compatible providers in [providers.yaml](../providers/providers.yaml): `openai` (no default model), `baseten` and `nebius` (a DeepSeek default each). Each row names its key variable (`OPENAI_API_KEY`, `BASETEN_API_KEY`, `NEBIUS_API_KEY`), read from a git-ignored `.env` (copy [.env.example](../.env.example)) or the Modal secret `llm-judge`. The judge picks a row with `JUDGE_PROVIDER`; `JUDGE_MODEL`, `JUDGE_BASE_URL` and `JUDGE_API_KEY` override it. With no `JUDGE_PROVIDER` the judge uses `openai` and needs `JUDGE_MODEL`, as before.

`ChatClient` counts the provider-reported `prompt_tokens` and `completion_tokens`, calls and retries, and the judge logs them once per task. That is the input step 3 above asked for.

The URLs and DeepSeek ids come from the providers' docs, not from a live model list. Confirm each id and its price before a full run. The HLE judge sends a strict `json_schema` response format, and a provider may reject it for a given model: a 4xx fails the run at once, not after retries. Check it in the pilot.
