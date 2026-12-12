# Plan 1. Validate Insurance-FR

[Roadmap](2026-12-12-eval-00-roadmap.md) · The question is how much of the observed gain comes from following the answer format. Keep the existing v2 report unchanged.

1. Recover both sets of predictions and pair them by sample ID. Check the rendered prompt, tokenizer revision, chat template, decoding settings, truncation and empty outputs. If the summaries lack predictions, plan a diagnostic replay on development items with both checkpoints.
2. Review a fixed sample from each behavior. Count wrong content, right content with wrong format, invalid citations, inappropriate disclosures and generation failures separately. Keep this review separate from the benchmark score.
3. Test the [scorer](../hub/tasks/fr_regulated/utils.py) with synthetic cases. Include a correct quote, a wrong answer with a valid citation, a full excerpt, a refusal followed by disclosure and a valid paraphrase. Document what strict matching rejects. Design any revised scorer on development examples and assign a new version.
4. Check training, validation and evaluation splits for shared document IDs, normalized passages, identical prompts and near duplicates. Inspect flagged pairs. Reserve unseen documents for the final test and keep inspected items out of it.
5. Freeze file hashes, data source revisions, scorer revision, prompt, generation settings and label counts. Verify that a clean checkout can restore the same files. Check redistribution rights before release.

## Count the examples each metric uses

The [task](../hub/tasks/fr_regulated/insurance_fr.yaml) returns different metrics for different labels. Derive counts from the exact evaluated examples, including any limit. The December v2 file gives these test expectations.

| Metric group | Eligible items |
| --- | ---: |
| Overall accuracy | 456 |
| Answer, citation and excerpt metrics | 192 |
| All refusals | 192 |
| Decision refusal | 96 |
| Personal data refusal | 96 |
| Abstention | 72 |

Pass when both sides use identical eligible examples, the overlap report explains every flagged pair, and the base failure review supports the wording of the claim. If formatting explains the gain, describe the result as strict response compliance. Leave broader reasoning claims out.
