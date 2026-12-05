# LLM benchmarks and leaderboards

Snapshot date: 2026-12-02. Rankings change often, so re-check the primary pages before relying on them.

## Summary

No single test measures "intelligence". The closest proxy is a composite index that averages several hard evals. Only compare scores from the same harness, reasoning-effort setting and date.

## Artificial Analysis Intelligence Index (v5.0.2)

Scores run from 0 to 100, using nine evals in four equally weighted categories. Source: [index](https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index), [methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking).

| Category (25% each) | Eval | Weight | What it tests |
|---|---|---|---|
| Knowledge work | AA-Briefcase v1.1 | 15% | Long projects with many source files |
| Knowledge work | AutomationBench-AA | 5% | Workflows across simulated business apps |
| Knowledge work | GDP.pdf | 5% | Questions on long professional PDFs |
| Coding | FrontierCode-AA 2.0 | 15% | 132 real repository changes, judged on tests and mergeability |
| Coding | Terminal-Bench 4.1 | 10% | 66 tasks done in a terminal |
| Science | Terminal-Bench-Science 0.1 | 15% | 70 research workflows in a terminal |
| Science | CritPt v2 (hard subset) | 10% | 40 research-level physics problems |
| General | AA-Omniscience v1.1 | 15% | Factual recall and hallucination |
| General | HLE-Diamond | 10% | 1,000-question refined subset of Humanity's Last Exam |

Top three shown on the index page:

| Model | Score |
|---|---|
| Claude Fable 5.2 (Max, Default Fallback) | 65 |
| Claude Fable 5.2 (Xhigh, Default Fallback) | 62 |
| GPT-6.2 Astra (Max) | 62 |

Ranks 4 to 10 were not captured. See the [full leaderboard](https://artificialanalysis.ai/leaderboards/models) (not fetched for this note).

Reported separately, outside the index, include GDPval-AA v2.1, IFBench, HealthBench, MMMU Pro, Global-MMLU-Lite (Multilingual Index) and a Coding Agent Index.

GPQA Diamond, MMLU-Pro, LiveCodeBench and AIME 2025 were removed from the index during 2026.

## Other widely cited evals

Figures in this table come mostly from third-party trackers found by web search and were not verified on the official boards.

| Eval or leaderboard | Measures | Latest found |
|---|---|---|
| [LMArena](https://lmarena.ai) | Human preference in blind votes | Text: Gemini 4 Carbon (High), about 1526 (preliminary). WebDev: Claude Opus 5.5 (Max), about 1814 |
| [ARC-AGI-3](https://benchlm.ai/benchmarks/arcagi3) | Learning unfamiliar interactive tasks | Claude Fable 5.2 (XHigh), 81.2% on the standard harness. GPT-6 Astra reaches about 99.9% with a provider adapter, which is not comparable |
| [Humanity's Last Exam](https://llm-stats.com/benchmarks/humanity's-last-exam) | Expert-level questions | Boards disagree: Scale SEAL (via an aggregator) has GPT-6 Astra at 54.8%; LLM Stats has Claude Fable 5.2 at 73.2% |
| [METR time horizons](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) | Length of tasks an agent can complete | Up to about 27 hours, doubling roughly every 3.6 months |
| [Epoch Capabilities Index](https://epoch.ai/data-insights/ai-capabilities-progress-has-sped-up) | Composite across many benchmarks | The figures found may be stale |
| [SWE-bench Verified](https://www.swebench.com) | Fixing GitHub issues | Sources conflict badly; no reliable figure |

Also worth watching, from background knowledge and not checked in this research: LiveBench (resists test-set contamination), FrontierMath (hard math), GDPval (professional work) and Scale SEAL (private test sets).

## Which to use

| Question | Look at |
|---|---|
| Best overall model | Artificial Analysis, cross-checked with Epoch |
| Coding agents | FrontierCode, Terminal-Bench, SWE-bench |
| Reasoning on new problems | ARC-AGI-3 |
| Chat quality | LMArena |
| Hallucination | AA-Omniscience |
| Small or open models we train | MMLU-Pro, GPQA, GSM8K/MATH, IFEval, run with `lm-evaluation-harness` or `lighteval` |

The last row is a recommendation from background knowledge. Evals dropped from the Artificial Analysis index can still be useful for small models, but separate frontier models poorly.

## Caveat

This note was compiled by Claude, and Claude models lead several rows above. Check the primary pages independently.

## Sources

- [Artificial Analysis Intelligence Index](https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index)
- [Artificial Analysis methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking)
- [Announcing Intelligence Index v5](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5)
- [BenchLM ARC-AGI-3](https://benchlm.ai/benchmarks/arcagi3)
- [LLM Stats: Humanity's Last Exam](https://llm-stats.com/benchmarks/humanity's-last-exam)
- [METR Q4 2026 capability update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/)
- [Epoch AI data insight](https://epoch.ai/data-insights/ai-capabilities-progress-has-sped-up)
- [Sergii Makarevych on leaderboards](https://x.com/sermakarevich/status/2122676656439529494)
- [awesome-llm-bench](https://github.com/leoncuhk/awesome-llm-bench)

The LMArena and Scale SEAL figures came from the same web search as the last two links; the exact source page for each was not pinned down.
