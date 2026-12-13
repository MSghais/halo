"""CISA ICS advisory seeds: page parsing, program-read golds and web-search collection."""

import random
import unittest
from dataclasses import replace

from posttrain.synth.check import check_template_answer, gold_answer
from posttrain.synth.domains.cyber.advisory import (
    ADVISORY_TASKS,
    build_advisory_seeds,
    cvss_score_seed,
    cwe_choice_seed,
    parse_ics_advisory,
    search_ics_advisories,
)
from posttrain.synth.generate import build_parser
from posttrain.synth.meta import domain_spec
from posttrain.websearch.types import Page, SearchHit

URL = "https://www.cisa.gov/news-events/ics-advisories/icsa-25-289-08"

CURRENT = """# Siemens SINEC NMS

## 1. EXECUTIVE SUMMARY

- **Vendor**: Siemens

## 3. TECHNICAL DETAILS

### 3.1 AFFECTED PRODUCTS

Siemens reports that the following products are affected:

- SINEC NMS: Versions prior to V4.0 SP1

### 3.2 VULNERABILITY OVERVIEW

#### **3.2.1** [**IMPROPER NEUTRALIZATION OF SPECIAL ELEMENTS USED IN AN SQL COMMAND ('SQL INJECTION') CWE-89**](https://cwe.mitre.org/data/definitions/89.html)

**IMPROPER NEUTRALIZATION OF SPECIAL ELEMENTS USED IN AN SQL COMMAND ('SQL INJECTION') CWE-89**

Affected applications are vulnerable to SQL injection through the [getTotalAndFilterCounts](https://example.test) endpoint.

[CVE-2025-40755](https://www.cve.org/CVERecord?id=CVE-2025-40755) has been assigned to this vulnerability. A CVSS v3.1 base score of 8.8 has been calculated; the CVSS vector string is ([CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H](https://www.first.org/cvss/calculator/3.1)).

A CVSS v4 score has also been calculated for CVE-2025-40755. A base score of 8.7 has been calculated; the CVSS vector string is ([CVSS:4.0/AV:N/AC:L/AT:N/PR:L/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N](https://x.test)).

#### 3.2.2 [CLEARTEXT TRANSMISSION OF SENSITIVE INFORMATION CWE-319](https://cwe.mitre.org/data/definitions/319.html)

The product sends session tokens without encryption.

CVE-2025-40756 has been assigned to this vulnerability. A CVSS v3 base score of 5.3 has been calculated; the CVSS vector string is ([AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N](https://www.first.org/cvss/calculator/3.0)).

### 3.3 BACKGROUND

- **COUNTRIES/AREAS DEPLOYED:** Worldwide
"""

# Older layout: section 4.2, no bold heading, "has been assigned" wording.
OLDER = """# Delta Electronics DIAEnergie

## 4. TECHNICAL DETAILS

### 4.1 AFFECTED PRODUCTS

* DIAEnergie: All versions prior to 1.9

### 4.2 VULNERABILITY OVERVIEW

#### 4.2.1    [PATH TRAVERSAL CWE-22](https://cwe.mitre.org/data/definitions/22.html)

The affected product is vulnerable to path traversal attacks, which may allow writing arbitrary files.

[CVE-2022-25347](https://nvd.test) has been assigned to this vulnerability. A CVSS v3.1 base score of 9.8 has been assigned; the CVSS vector string is ([CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H](https://x.test)).
"""


def _page(markdown: str, url: str = URL, *, allowed: bool = True) -> Page:
    return Page(url=url, title="", markdown=markdown, backend="test", fetched_at="2026-12-13T00:00:00Z",
                sha256="abc", license="us-gov-public-domain" if allowed else None, allowed=allowed)


def _advisory(markdown: str = CURRENT, url: str = URL):
    advisory = parse_ics_advisory(_page(markdown, url))
    assert advisory is not None
    return advisory


class ParseTests(unittest.TestCase):
    def test_reads_one_weakness_per_v31_block_and_skips_v30(self):
        advisory = _advisory()
        self.assertEqual(advisory.title, "Siemens SINEC NMS")
        self.assertIn("Versions prior to V4.0 SP1", advisory.affected)
        [vuln] = advisory.vulns  # the CWE-319 block states only a v3.0 vector
        self.assertEqual((vuln.cve_id, vuln.cwe, vuln.cvss_score), ("CVE-2025-40755", "CWE-89", 8.8))
        self.assertEqual(vuln.cvss_vector, "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H")
        self.assertTrue(vuln.cwe_name.startswith("IMPROPER NEUTRALIZATION"))
        self.assertEqual(
            vuln.description,
            "Affected applications are vulnerable to SQL injection through the getTotalAndFilterCounts endpoint.",
        )

    def test_reads_the_older_numbering_and_heading_style(self):
        [vuln] = _advisory(OLDER, URL.replace("25-289-08", "22-081-01")).vulns
        self.assertEqual((vuln.cve_id, vuln.cwe, vuln.cwe_name, vuln.cvss_score),
                         ("CVE-2022-25347", "CWE-22", "PATH TRAVERSAL", 9.8))
        mixed = OLDER.replace("PATH TRAVERSAL CWE-22", "Path Traversal CWE-22")
        self.assertEqual(_advisory(mixed, URL.replace("25-289-08", "22-081-01")).vulns[0].cwe_name, "PATH TRAVERSAL")

    def test_refuses_pages_that_are_not_ics_advisories(self):
        self.assertIsNone(parse_ics_advisory(_page(CURRENT, "https://www.cisa.gov/news-events/alerts/2025/x")))
        self.assertIsNone(parse_ics_advisory(_page("# Title\n\nNo overview here.")))


class SeedTests(unittest.TestCase):
    def test_cvss_gold_is_computed_and_the_stated_score_hidden(self):
        advisory = _advisory()
        seed = cvss_score_seed(advisory, advisory.vulns[0], random.Random(0))
        self.assertEqual(gold_answer(seed["gold"]), "HIGH 8.8")
        self.assertNotIn("8.8", seed["question"])
        self.assertIn("CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H", seed["question"])
        self.assertEqual(seed["source"]["url"], URL)
        self.assertTrue(check_template_answer("Steps.\nFinal: HIGH 8.8", seed["gold"])["ok"])
        self.assertFalse(check_template_answer("Steps.\nFinal: HIGH 8.1", seed["gold"])["ok"])

    def test_cvss_seed_dropped_when_the_advisory_misstates_its_score(self):
        advisory = _advisory()
        wrong = replace(advisory.vulns[0], cvss_score=9.1)
        self.assertIsNone(cvss_score_seed(advisory, wrong, random.Random(0)))

    def test_cwe_options_hold_the_truth_once_and_no_broad_cwe(self):
        advisory = _advisory()
        names = {"CWE-89": "SQL INJECTION", "CWE-22": "PATH TRAVERSAL", "CWE-79": "XSS",
                 "CWE-787": "OUT-OF-BOUNDS WRITE", "CWE-20": "IMPROPER INPUT VALIDATION"}
        seed = cwe_choice_seed(advisory, advisory.vulns[0], random.Random(1), cwe_names=names)
        options = [line for line in seed["question"].splitlines() if line[:3] in {"A. ", "B. ", "C. ", "D. "}]
        self.assertEqual(len(options), 4)
        self.assertNotIn("CWE-20", seed["question"])
        letter = gold_answer(seed["gold"])
        self.assertTrue(next(o for o in options if o.startswith(letter)).startswith(f"{letter}. CWE-89 "))

    def test_cwe_seed_needs_three_distractors(self):
        advisory = _advisory()
        self.assertIsNone(cwe_choice_seed(advisory, advisory.vulns[0], random.Random(0),
                                          cwe_names={"CWE-89": "SQL", "CWE-22": "PATH"}))

    def test_builder_takes_tasks_in_turn_and_rejects_unknown(self):
        advisories = [_advisory(), _advisory(OLDER, URL.replace("25-289-08", "22-081-01"))]
        seeds = build_advisory_seeds(advisories, n=10, tasks=["cvss_score"])
        self.assertEqual({s["topic"] for s in seeds}, {"cvss_score"})
        self.assertEqual(len(seeds), 2)
        with self.assertRaises(ValueError):
            build_advisory_seeds(advisories, n=2, tasks=["exploit_steps"])

    def test_builder_uses_one_cve_per_shared_description(self):
        advisory = _advisory()
        [vuln] = advisory.vulns
        twin = replace(vuln, cve_id="CVE-2025-40756", cvss_vector="CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
                       cvss_score=9.8)
        seeds = build_advisory_seeds([replace(advisory, vulns=(vuln, twin))], n=10, tasks=["cvss_score"])
        self.assertEqual(len(seeds), 1)


class FakeClient:
    def __init__(self, hits, pages):
        self.hits, self.pages, self.extracted = hits, pages, []

    def search(self, query, *, max_results, domains):
        return self.hits

    def extract(self, urls):
        self.extracted = list(urls)
        return [self.pages[u] for u in urls if u in self.pages]


class SearchTests(unittest.TestCase):
    def test_keeps_allowed_advisory_pages_once(self):
        other = "https://www.cisa.gov/news-events/ics-advisories/icsa-22-081-01"
        hits = [SearchHit(url=URL + "?x=1", title="", snippet="", score=1.0),
                SearchHit(url=URL, title="", snippet="", score=1.0),
                SearchHit(url="https://www.cisa.gov/news-events/alerts/2026/x", title="", snippet="", score=1.0),
                SearchHit(url=other, title="", snippet="", score=1.0)]
        client = FakeClient(hits, {URL: _page(CURRENT), other: _page(OLDER, other, allowed=False)})
        found = search_ics_advisories(client, ["q1", "q2"], domains=["cisa.gov"], per_query=5)
        self.assertEqual(client.extracted, [URL, other])
        self.assertEqual([a.url for a in found], [URL])


class DomainTests(unittest.TestCase):
    def test_taxonomy_and_cli(self):
        spec = domain_spec("cyber_advisory")
        self.assertEqual(tuple(spec["topics"]), ADVISORY_TASKS)
        self.assertEqual((spec["hub_family"], spec["hub_subset"]), ("cyber", "advisory"))
        self.assertTrue(spec["search_queries"])
        args = build_parser().parse_args(["advisory", "--tasks", "cwe_choice", "--no-publish"])
        self.assertEqual((args.mode, args.domain, args.tasks), ("advisory", "cyber_advisory", "cwe_choice"))


if __name__ == "__main__":
    unittest.main()
