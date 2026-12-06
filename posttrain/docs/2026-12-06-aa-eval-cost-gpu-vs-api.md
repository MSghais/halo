# Cost and time of the AA evals: Modal GPU, per-token API, and the judge

**Date:** 2026-12-06  
**Status:** Estimate before any run. Nothing here was measured. Each input is marked **measured** (counted from the datasets or this repo), **looked up** (a price from third-party aggregators, not the provider's own page), or **assumed** (a guess). The pilot in [§5](#5-turning-the-estimate-into-measurements) replaces the assumed rows.

This note covers what [2026-12-06-aa-benchmark-cost-estimation.md](2026-12-06-aa-benchmark-cost-estimation.md) could not: the agent harnesses now exist ([modal/agent_eval_app.py](../modal/agent_eval_app.py), [hub/agentic/](../hub/agentic/)), and the student can be served from a Modal GPU or a per-token API. The benchmarks, their judges and harnesses are declared in [hub/benchmarks.yaml](../hub/benchmarks.yaml); the run commands are in [modal/README.md §7.1](../modal/README.md#71-artificial-analysis-intelligence-index-evals).

## 1. Unit prices (looked up)

| Item | Price | Source |
| --- | --- | --- |
| Modal H100 | $3.95/h ($0.001097/s) | aggregators citing modal.com/pricing |
| Modal Function CPU / memory | $0.0000131 per core-s, $0.00000222 per GiB-s | same |
| Modal Sandbox CPU / memory | $0.00003942 per core-s, $0.00000667 per GiB-s | same; about 3× the Function rate |
| Ministral 3 8B on Mistral's API | $0.15 / $0.15 per M input / output, $0.015 cached input | pricepertoken, APIpulse, costperprompt |
| GPT-5.6 Luna (AA's own HLE / Omniscience judge) | $0.20 / $1.20 per M; cached input assumed $0.02 | agentping, usagepricing |
| DeepSeek-V4-Pro on Nebius | $1.32 / $3.96 per M | nebius.com model page (0813) |

Check each against the provider's page before a full run. DeepSeek is text-only: it cannot grade Briefcase, whose judge reads slide, page and video-frame images.

## 2. Which benchmark bills what

| Benchmark | Items | Graded by | Bills |
| --- | --- | --- | --- |
| MMLU-Pro, GPQA Diamond, AIME 2025 | 12,032 / 198 / 30 | exact match | student generation |
| HLE text-only, HLE-Diamond, AA-Omniscience | 2,158 / 1,000 / 300 (**measured**) | LLM judge | student generation + judge |
| Terminal-Bench 4.1, Terminal-Bench-Science 0.1 | 66×3, 70×3 trials | tests in the sandbox | agent model + sandboxes |
| AutomationBench (public) | 600 | code checks on simulated apps | agent model |
| AA-Briefcase-Lite | 4 tasks, 55 binary checks | LLM judge with images | agent model + sandboxes + judge |

The agentic coding benchmarks call no judge. Their cost is the agent model and the sandboxes.

## 3. How each figure is computed

**Judge:** `N × (input_tokens × p_in + output_tokens × p_out)`, with input = judge template + question + gold + student response.

| Benchmark | Judge input / output tokens per call | Basis |
| --- | --- | --- |
| HLE, HLE-Diamond | 271 + 200 + 10 + 1,500 / 650 (incl. reasoning) | template **measured**; question and response length **assumed** |
| AA-Omniscience | 1,425 + 43 + 6 + 100 / 300 | template and question **measured**; rest **assumed** |
| Briefcase | ~15,000 / 1,300 | **assumed**: rendered deliverables (text plus images) per check |

**Sandboxes:** trials × hours per trial × sandbox rate. A Terminal-Bench sandbox of 2 cores and 4 GiB (**assumed**; tasks declare their own) costs $0.38/h; a Briefcase sandbox (4 cores, 8 GiB, set in `briefcase_agent.py`) costs $0.76/h. Trial durations are **assumed**: 20 min for Terminal-Bench 4.1, 36 min for Science, 1.5 h per Briefcase task.

**GPU:** hours the function holds the H100 × $3.95.

- **lm-eval** generates with transformers' `generate`, at an **assumed** 600–900 tokens/s overall at batch ~32.
- **Long answers set the hours.** At temperature 0 an 8B model sometimes loops to the 16,384-token cap, and one such answer holds its batch for ~16k decode steps. This is reasoned from how lm-eval batches, not measured, and it is why the HLE ranges are wide and a single call can reach `release_app.py`'s 4 h timeout.
- **Agentic runs** hold vLLM for the slowest harness: trials ÷ concurrency × minutes per trial.

**Agent tokens on a per-token API:** every step re-sends the whole context, so input grows with the square of the step count. A prompt cache bills the repeated prefix at 10%. The loop below produced the figures in §4; `S`, `d`, `o` and the step counts are **assumed**.

```python
CTX = 128_000

def trial(steps, s, d, o, summarize_at=None):
    """(uncached input, cached input, output) tokens of one agent trial."""
    ctx, new_in, cached, out = s, 0, 0, 0
    for i in range(steps):
        new_in += s if i == 0 else d
        cached += ctx - d if i else 0
        out += o
        ctx += d
        if summarize_at and ctx > summarize_at:   # Stirrup summarizes at 70% of the window
            ctx = s + 4000
        if ctx > CTX:                             # the server rejects the request: the trial ends
            break
    return new_in, cached, out

# name: (trials, typical steps, worst steps, S, d, o)
BENCHES = {
    "Terminal-Bench 4.1": (198, 40, 500, 3000, 800, 250),
    "Terminal-Bench-Science": (210, 60, 1000, 3000, 800, 250),
    "AutomationBench": (600, 25, 50, 5000, 1000, 200),
    "Briefcase-Lite": (4, 150, 500, 8000, 1500, 400),   # summarize_at = 0.7 × (128k − 16k)
}
```

"Typical" assumes the agent stops after 25–60 steps; "worst" assumes it loops to the step cap or the context limit, which an 8B model may well do.

## 4. Results

### Judge, per full pass

| Benchmark | GPT-5.6 Luna | DeepSeek-V4-Pro |
| --- | --- | --- |
| HLE text-only (2,158) | $2.5 | $11.2 |
| HLE-Diamond (1,000) | $1.2 | $5.2 |
| AA-Omniscience (300) | $0.2 | $1.0 |
| Briefcase (55 checks) | $0.25 | cannot (text-only) |
| **Total** | **~$4** | **~$18** (without Briefcase) |

### Agent model on a per-token API, per full pass

| Benchmark | Input tokens (typical / worst) | Ministral 3 8B, cached | GPT-5.6 Luna, cached |
| --- | --- | --- | --- |
| Terminal-Bench 4.1 | 147M / 2,033M | $3 / $35 | $7 / $55 |
| Terminal-Bench-Science | 335M / 2,156M | $7 / $37 | $12 / $58 |
| AutomationBench | 255M / 885M | $7 / $19 | $12 / $31 |
| Briefcase-Lite | 25M / 89M | $1 / $2 | $1 / $3 |
| **Total** | | **$18 / $93** | **$32 / $146** |

Without a prompt cache the Ministral totals are $115 typical and $780 worst. A self-hosted vLLM caches the prefix for free, so the GPU bill depends on hours, not on tokens.

### Full pass per model, three ways

| | A. Modal GPU (current code) | B. Student on Mistral's API | C. GPT-5.6 Luna as the agent (reference) |
| --- | --- | --- | --- |
| lm-eval part | $40–75 (11–19 GPU-h) | ~$6 in tokens | n/a |
| Agent model | $16–32 (4–8 GPU-h at concurrency 16) | $18 typical / $93 worst | $32 / $146 |
| Sandboxes | ~$80 | ~$80 | ~$80 |
| Judge | ~$4 | ~$4 | ~$4 |
| **Total** | **~$140–190** | **~$110–185** | **~$115–230** |
| Wall time | 4–8 h | 4–8 h (sandboxes set the pace) | 4–8 h |

Path B serves only Mistral's own weights. A Halo-trained checkpoint needs a dedicated deployment, billed by the hour like path A. B also changes the chat template, sampling defaults and tool-call parsing, so a baseline from B and a tuned score from A differ by more than the training: compare checkpoints through the same path.

### What to run, and what it costs

| Run | Contents | Cost | Wall time |
| --- | --- | --- | --- |
| Pilot (once) | lm-eval: `aime25`, `gpqa_diamond`, `hle_diamond --limit 50`, `aa_omniscience --limit 50`, `mmlu_pro --limit 20`; agentic: `--n-tasks 2` on every harness | ~$12–15 | 2–3 h, plus ~20 min for the first image build |
| Baseline (once, path A) | everything in the full pass | ~$125–160 | 4–8 h with the lm-eval tasks in parallel calls |
| Quick check per checkpoint | GPQA, AIME 2025, AA-Omniscience, HLE-Diamond, the domain's `stretch` slices | ~$8–15 (judge ~$1.5) | 1.5–3 h |
| Full lm-eval per checkpoint | v3 core, HLE, HLE-Diamond, Omniscience | ~$30–50 | 3–4 h |
| Full agentic per checkpoint | the four harnesses (+ LoRA merge, under $1) | ~$100–115 | 4–8 h |

## 5. Turning the estimate into measurements

| Unknown | Where the pilot records it |
| --- | --- |
| Student response length | `eval/<label>/samples_*.jsonl` from lm-eval |
| Judge tokens | the usage `ChatClient` logs per task |
| Agent steps and trial time | harbor's per-trial `result.json`, AutomationBench's export (`steps`, tokens), Briefcase's `*_transcript.json` |
| GPU hours | the Modal dashboard per function call |

Put the measured values in place of the assumed rows in §3 and re-run the arithmetic.

## 6. What moves the bill

1. **Agent step counts.** They change the agentic totals by 5–10×. There is no data for Ministral 3 8B on these harnesses yet.
2. **Long answers on the HF backend.** Run each judged task in its own `release_app.py::evaluate` call to stay under the 4 h timeout. Moving `release_app.py` to lm-eval's vLLM backend would cut the lm-eval GPU part from ~11 h to about 1–2 h per model (~$5–10); that is a code change not made yet.
3. **Seeds.** At temperature 0 several seeds repeat the same generations. Use `seeds: [1]` for judged and agentic runs.
4. **Agent concurrency.** `--concurrency 32` about halves the agentic wall time and GPU hours; sandbox dollars stay, being paid per trial-hour.
5. **Terminal-Bench-Science** is about half the agentic bill. Leave it out of quick checks outside the science domains.
6. **Not counted:** harbor retries, image builds, vLLM startup (~10 min), rate-limit slowdowns.

## Sources

- Modal: [dupple](https://dupple.com/learn/modal-pricing), [continuumcode](https://continuumcode.ai/guides/modal-pricing/), [budgetforge](https://www.budgetforge.dev/tools/modal-pricing-2026), [cloudgpuprices](https://cloudgpuprices.com/vendors/modal)
- Ministral 3 8B: [pricepertoken](https://pricepertoken.com/pricing-page/model/mistral-ai-ministral-8b-2512), [APIpulse](https://www.getapipulse.com/blog-ministral-3-8b-pricing.html), [costperprompt](https://costperprompt.com/models/mistralai-ministral-8b-2512)
- OpenAI: [agentping](https://agentping.io/llm-api-pricing/openai), [usagepricing](https://www.usagepricing.com/ai-token-pricing/openai), [bearly](https://bearly.ai/guides/openai-api-pricing)
- Nebius DeepSeek-V4-Pro: [nebius.com](https://nebius.com/models/deepseek-ai/DeepSeek-V4-Pro-0813), [allaimodel](https://allaimodel.com/providers/nebius)
- AA settings and judge models: [AA methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking)
