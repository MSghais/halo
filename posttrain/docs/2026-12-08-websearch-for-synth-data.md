# Web search for synthetic data (brainstorm)

Web search helps most where the teacher's knowledge is missing, stale or can't be checked. It helps least where a computation can do the checking.

## Current state

- Grounded mode can pull allowlisted pages as excerpt seeds (`fetch_web_seeds` in `synth/grounded.py`), from one fixed `web_query` against legifrance and europa.
- `websearch/licensing.yaml` allows US government, EU, UK, French law and Wikipedia sites, and stamps a licence on each page.
- `synth/taxonomy.yaml` lists a `tool_trace` task type that nothing produces yet.

## Where it makes sense

1. **Search queries driven by coverage, not one fixed query.** Generate a query per taxonomy leaf (domain × topic × difficulty), e.g. "franchise assurance habitation calcul" for `insurance/franchise`, and fill under-covered leaves first. The taxonomy then drives sourcing instead of being a quota list. Cheapest change, biggest effect on diversity.
2. **Knowledge the teacher doesn't have (freshness).** Regulation changes, new CVEs (nvd.nist.gov), CISA advisories, recent EU acts. Teachers are confidently wrong past their cutoff: ground these in a dated page and phrase them "as of <date>" so the model ties facts to time.
3. **Checking free-form answers where there's no gold.** Extract the answer's factual claims, search for each, keep the row only if retrieved text supports every claim. Stronger than an LLM judge alone, which shares the teacher's blind spots.
4. **Refuse and abstain data.** A search that finds nothing, or sources that disagree, seeds abstain rows ("the sources don't settle this"). Pairing a question with a relevant but insufficient passage teaches the model not to fill gaps from memory. Fits the existing `abstain` and `refuse_*` labels.
5. **Multi-hop questions.** Join two pages, e.g. an EU directive and its French transposition, or a CVE and the NIST control that mitigates it. Questions needing both are hard in a real way, not just longer.
6. **Real-world problems and solutions.** SEC enforcement actions, CISA incident advisories and Federal Register rulings become scenario problems ("a firm did X; what rule applies, what's the exposure?"), with the solution taken from the source document rather than invented by the teacher.
7. **MCQ distractors.** Pull wrong options from neighbouring pages (a similar article, the previous version of a rule). More realistic than teacher-written distractors.
8. **Search trajectories as training data (`tool_trace`).** The query → read → refine → cite → answer sequence is the data. Only worth it if an eval in `hub/agentic/` rewards research behaviour; the search client and its cache already give the tools and reproducibility.

## Where it doesn't help, or hurts

- **Physics and math worked solutions:** check by computation (the numeric tolerance check, sympy), not search.
- **Searching for "questions like X":** benchmarks are on the web, so this leads straight to contamination. Search for source material, never question banks. The allowlist protects us; be careful which domains get added.
- **Prompt injection:** retrieved pages enter the teacher's prompt. Treat them as data, strip instruction-like text, never let page text pick tools or labels.
- **Licensing:** Wikipedia is CC-BY-SA, so derived rows may carry share-alike obligations. Keep the licence stamp on every row and filter by licence at publish time.
- **Reproducibility:** pages change. Cache with fetch date and content hash in row metadata so a dataset can be rebuilt from the same text.

## Priority

1. #1 coverage-driven queries: small change, unlocks the rest.
2. #3 claim verification: biggest quality gain for grounded free-form answers.
3. #4 abstain from thin evidence: nearly free once #1 exists.
4. #5 and #6 multi-hop and case-based problems: where the harder, more valuable rows come from.
5. #8 `tool_trace` trajectories: only if an agentic eval needs it.

## Does a search agent make sense?

Yes, for some of the uses above: the ones where the next query depends on what the last page said. The rest only need a fixed search call.

| Use | Agent? | Why |
|---|---|---|
| #1 coverage-driven queries | No | One query per taxonomy leaf is a template; deterministic and reproducible. |
| #2 freshness | Partly | Finding *what changed* (a new act, an amended article) takes a few rounds of searching and following links; grounding a question in the page found is fixed. |
| #3 claim verification | Partly | A fixed search per claim covers most of it; an agent helps when the first result is off and the query needs refining. Cap it at 2–3 rounds. |
| #4 abstain from thin evidence | No | "Search returned little or conflicting text" is a deterministic signal. |
| #5 multi-hop | Yes | Finding the second page (the transposition, the matching NIST control) depends on reading the first. |
| #6 case-based problems | Yes | Picking a usable case, then finding the rule it hinges on, is a read-then-search loop. |
| #7 MCQ distractors | No | Neighbouring pages come from one related-search call. |
| #8 `tool_trace` trajectories | Required | The agent's trajectory is the data. |

### Design rules if we build one

- **It produces a source pack, not rows.** Output: URLs, fetch date, content hash, licence stamp, and a short note on why each page belongs together (for #5 and #6). The deterministic pipeline then generates and checks the rows from that pack, so provenance stays "seed + prompt version + teacher".
- **The allowlist lives in the tool, not the prompt.** The search and fetch tools refuse any host outside `licensing.yaml`; the agent can't talk its way past it.
- **Budgets per task.** Cap rounds, pages fetched and tokens per pack; log what each pack cost.
- **Page text is data.** Fetched pages never choose tools, labels or the next URL directly; strip instruction-like text before it reaches the agent.
- **Everything goes through the cache,** so a pack can be rebuilt from the same text.
- **Framework:** plain Python with native tool-calling is enough for a single search-and-read loop. LangGraph only if packs need human approval or resumable state (see the [synth agent overview](2026-12-08-synth-agent-overview.md)).

**Order:** build #1, #3 and #4 without an agent first. Add the agent for #5 and #6 once those work, and for #8 only if an agentic eval needs it.

See also: [best practices for synthetic data](2026-12-08-best-practices-synth-data.md), [synth agent overview](2026-12-08-synth-agent-overview.md) (source discovery, item 2 there).
