"""CVE triage seeds: CVSS v3.1 maths, NVD parsing and paging, label golds and seed builders."""

import random
import re
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path

from posttrain.synth.check import check_template_answer, compare_answers, gold_answer, is_checkable_answer, label_gold
from posttrain.synth.decontam import extract_row_text
from posttrain.synth.domains.cyber.cve import (
    CVE_TASKS,
    build_cve_seeds,
    cvss31_base_score,
    cvss31_severity,
    cvss_score_seed,
    cwe_choice_seed,
    kev_status_seed,
    parse_cvss31_vector,
    patch_priority_seed,
    priority_first,
)
from posttrain.synth.domains.cyber.nvd import (
    MAX_WINDOW_DAYS,
    CveRecord,
    KevEntry,
    NvdClient,
    parse_cve,
    publication_windows,
)
from posttrain.synth.generate import build_parser
from posttrain.synth.meta import domain_spec
from posttrain.websearch import LicensePolicy

POLICY = LicensePolicy({"nvd.nist.gov": "us-gov-public-domain"})


def _api_cve(cve_id="CVE-2024-50603", *, vector="CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", score=9.8,
             severity="CRITICAL", kev=True, status="Analyzed", cwe="CWE-78"):
    cve = {
        "id": cve_id,
        "published": "2025-01-08T01:15:07.127",
        "vulnStatus": status,
        "descriptions": [{"lang": "es", "value": "otro"}, {"lang": "en", "value": "OS command injection in Controller."}],
        "metrics": {"cvssMetricV31": [
            {"source": "cve@mitre.org", "type": "Secondary",
             "cvssData": {"vectorString": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", "baseScore": 10.0, "baseSeverity": "CRITICAL"}},
            {"source": "nvd@nist.gov", "type": "Primary",
             "cvssData": {"vectorString": vector, "baseScore": score, "baseSeverity": severity}},
        ]},
        "weaknesses": [{"source": "nvd@nist.gov", "type": "Primary", "description": [{"lang": "en", "value": cwe}]}],
    }
    if kev:
        cve.update(cisaExploitAdd="2025-01-16", cisaActionDue="2025-02-06",
                   cisaRequiredAction="Apply mitigations per vendor instructions.", cisaVulnerabilityName="Controller OS Command Injection")
    return cve


def _record(cve_id, vector, *, kev_due=None, cwes=("CWE-79",)):
    score = cvss31_base_score(vector)
    kev = KevEntry("name", date(2025, 1, 1), kev_due, "Patch.") if kev_due else None
    return CveRecord(cve_id, date(2025, 1, 1), f"Issue in product {cve_id}.", vector, score, cvss31_severity(score),
                     tuple(cwes), kev, f"https://nvd.nist.gov/vuln/detail/{cve_id}", "us-gov-public-domain", "2026-01-01T00:00:00+00:00", "h")


class CvssTests(unittest.TestCase):
    # Scores as NVD publishes them for these vectors.
    KNOWN = {
        "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H": 9.8,
        "AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H": 10.0,
        "AV:N/AC:L/PR:N/UI:R/S:C/C:L/I:L/A:N": 6.1,
        "AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H": 5.5,
        "AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H": 8.8,
        "AV:N/AC:H/PR:N/UI:N/S:U/C:H/I:N/A:N": 5.9,
        "AV:L/AC:L/PR:N/UI:R/S:U/C:H/I:H/A:H": 7.8,
        "AV:N/AC:L/PR:H/UI:N/S:C/C:H/I:H/A:H": 9.1,
        "AV:N/AC:L/PR:L/UI:N/S:C/C:L/I:L/A:N": 6.4,
        "AV:P/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N": 0.0,
    }

    def test_scores_match_published_values(self):
        for vector, score in self.KNOWN.items():
            with self.subTest(vector=vector):
                self.assertEqual(cvss31_base_score(f"CVSS:3.1/{vector}"), score)

    def test_severity_bands(self):
        self.assertEqual([cvss31_severity(s) for s in (0.0, 0.1, 3.9, 4.0, 6.9, 7.0, 8.9, 9.0, 10.0)],
                         ["NONE", "LOW", "LOW", "MEDIUM", "MEDIUM", "HIGH", "HIGH", "CRITICAL", "CRITICAL"])

    def test_malformed_vectors_raise(self):
        for bad in ("CVSS:3.0/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H",
                    "CVSS:3.1/AV:X/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:Q/C:H/I:H/A:H",
                    "CVSS:3.1/AV:N/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"):
            with self.subTest(vector=bad), self.assertRaises(ValueError):
                parse_cvss31_vector(bad)


class LabelGoldTests(unittest.TestCase):
    def test_only_the_exact_label_matches(self):
        gold = label_gold("CRITICAL 9.8")
        self.assertEqual(compare_answers("Critical 9.8", gold), ("match", "label"))
        for wrong in ("HIGH 9.8", "CRITICAL 9.7", "9.8 CRITICAL"):
            self.assertEqual(compare_answers(wrong, gold), ("mismatch", "label"))
        self.assertEqual(compare_answers("OVERDUE", label_gold("NOT OVERDUE"))[0], "mismatch")

    def test_wrong_label_fails_the_final_check_instead_of_reaching_the_judge(self):
        check = check_template_answer("steps\nFinal: HIGH 9.8", label_gold("CRITICAL 9.8"))
        self.assertEqual((check["ok"], check["verdict"]), (False, "mismatch"))

    def test_label_gold_is_checkable_and_exports_without_prefix(self):
        gold = label_gold("CVE-2024-1234")
        self.assertTrue(is_checkable_answer(gold))
        self.assertEqual(gold_answer(gold), "CVE-2024-1234")
        with self.assertRaises(ValueError):
            label_gold(" ")


class ParseCveTests(unittest.TestCase):
    def test_uses_the_nvd_primary_metric_and_kev_fields(self):
        record = parse_cve(_api_cve(), license="pd", fetched_at="t")
        self.assertEqual((record.cvss_score, record.cvss_vector, record.cwes),
                         (9.8, "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", ("CWE-78",)))
        self.assertEqual(record.description, "OS command injection in Controller.")
        self.assertEqual((record.kev.date_added, record.kev.action_due), (date(2025, 1, 16), date(2025, 2, 6)))
        self.assertEqual(record.url, "https://nvd.nist.gov/vuln/detail/CVE-2024-50603")

    def test_rejected_or_unscored_records_are_dropped(self):
        self.assertIsNone(parse_cve(_api_cve(status="Rejected"), license="pd", fetched_at="t"))
        unscored = _api_cve()
        unscored["metrics"]["cvssMetricV31"] = unscored["metrics"]["cvssMetricV31"][:1]
        self.assertIsNone(parse_cve(unscored, license="pd", fetched_at="t"))
        self.assertIsNone(parse_cve(_api_cve(kev=False), license="pd", fetched_at="t").kev)


class FakeNvd:
    def __init__(self, items, page=2):
        self.items, self.page, self.urls = items, page, []

    def __call__(self, url, *, headers):
        self.urls.append((url, dict(headers)))
        start = int(re.search(r"startIndex=(\d+)", url).group(1))
        chunk = self.items[start:start + self.page]
        return {"resultsPerPage": len(chunk), "startIndex": start, "totalResults": len(self.items),
                "vulnerabilities": [{"cve": c} for c in chunk]}


class NvdClientTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.sleeps = []

    def _client(self, fake, **kwargs):
        kwargs.setdefault("cache_dir", self.cache)
        return NvdClient(get=fake, policy=POLICY, sleep=self.sleeps.append, **kwargs)

    def test_pages_through_results_and_keeps_usable_records(self):
        items = [_api_cve(f"CVE-2025-{i:04d}") for i in range(5)] + [_api_cve("CVE-2025-9999", status="Rejected")]
        fake = FakeNvd(items)
        records = self._client(fake).records(start=date(2025, 1, 1), end=date(2025, 1, 31), kev_only=True)
        self.assertEqual(len(records), 5)
        self.assertEqual(len(fake.urls), 3)
        self.assertTrue(all("hasKev" in u and "pubStartDate=2025-01-01T00:00:00.000" in u for u, _ in fake.urls))
        self.assertEqual(records[0].license, "us-gov-public-domain")
        self.assertTrue(self.sleeps, "requests without a key must be spaced")

    def test_limit_stops_paging_early(self):
        fake = FakeNvd([_api_cve(f"CVE-2025-{i:04d}") for i in range(10)])
        self.assertEqual(len(self._client(fake).records(start=date(2025, 1, 1), end=date(2025, 1, 2), limit=3)), 3)
        self.assertEqual(len(fake.urls), 2)

    def test_cached_pages_need_no_network_and_offline_misses_raise(self):
        self._client(FakeNvd([_api_cve()])).records(start=date(2025, 1, 1), end=date(2025, 1, 2))
        offline_fake = FakeNvd([])
        offline = self._client(offline_fake, offline=True)
        self.assertEqual(len(offline.records(start=date(2025, 1, 1), end=date(2025, 1, 2))), 1)
        self.assertEqual(offline_fake.urls, [])
        with self.assertRaisesRegex(LookupError, "offline cache miss"):
            offline.records(start=date(2025, 3, 1), end=date(2025, 3, 2))

    def test_api_key_is_sent_as_a_header(self):
        fake = FakeNvd([_api_cve()])
        self._client(fake, api_key="k").records(start=date(2025, 1, 1), end=date(2025, 1, 2))
        self.assertEqual(fake.urls[0][1], {"apiKey": "k"})

    def test_windows_respect_the_api_range_limit(self):
        windows = list(publication_windows(date(2025, 1, 1), date(2025, 12, 31)))
        self.assertEqual(windows[0][0], date(2025, 1, 1))
        self.assertEqual(windows[-1][1], date(2025, 12, 31))
        self.assertTrue(all((hi - lo).days < MAX_WINDOW_DAYS for lo, hi in windows))
        self.assertTrue(all((b[0] - a[1]).days == 1 for a, b in zip(windows, windows[1:], strict=False)))

    def test_nvd_must_be_on_the_allowlist(self):
        with self.assertRaisesRegex(ValueError, "allowlist"):
            NvdClient(get=FakeNvd([]), policy=LicensePolicy({"sec.gov": "pd"}), cache_dir=None)


class SeedTests(unittest.TestCase):
    CRIT = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"  # 9.8
    MED = "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:C/C:L/I:L/A:N"  # 6.1
    HIGH = "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H"  # 8.8

    def test_cvss_seed_gold_and_nvd_disagreement(self):
        seed = cvss_score_seed(_record("CVE-1", self.CRIT), random.Random(0))
        self.assertEqual(seed["gold"], label_gold("CRITICAL 9.8"))
        self.assertIn(self.CRIT, seed["question"])
        self.assertNotIn("9.8", seed["question"])
        disagreeing = replace(_record("CVE-2", self.CRIT), cvss_score=9.9)
        self.assertIsNone(cvss_score_seed(disagreeing, random.Random(0)))

    def test_kev_status_gold_follows_the_stated_date(self):
        record = _record("CVE-3", self.CRIT, kev_due=date(2025, 2, 6))
        for s in range(20):
            seed = kev_status_seed(record, random.Random(s))
            as_of = date.fromisoformat(re.search(r"As of (\d{4}-\d{2}-\d{2})", seed["question"]).group(1))
            want = "OVERDUE" if as_of > date(2025, 2, 6) else "NOT OVERDUE"
            self.assertEqual(seed["gold"], label_gold(want))
        self.assertIsNone(kev_status_seed(_record("CVE-4", self.CRIT), random.Random(0)))

    def test_cwe_choice_points_at_the_true_cwe_and_skips_broad_distractors(self):
        record = _record("CVE-5", self.CRIT, cwes=("CWE-78",))
        pool = ["CWE-78", "CWE-79", "CWE-89", "CWE-22", "CWE-20", "CWE-284"]
        for s in range(10):
            seed = cwe_choice_seed(record, random.Random(s), cwe_pool=pool)
            letter = gold_answer(seed["gold"])
            self.assertRegex(seed["question"], rf"\n{letter}\. CWE-78\n")
            self.assertNotRegex(seed["question"], r"CWE-(20|284)\b")
        self.assertIsNone(cwe_choice_seed(_record("CVE-6", self.CRIT, cwes=("CWE-78", "CWE-77")), random.Random(0), cwe_pool=pool))

    def test_priority_follows_kev_then_score(self):
        late = _record("CVE-K1", self.MED, kev_due=date(2025, 3, 1))
        early = _record("CVE-K2", self.MED, kev_due=date(2025, 2, 1))
        top = _record("CVE-P1", self.CRIT)
        mid = _record("CVE-P2", self.HIGH)
        self.assertEqual(priority_first([late, top, early]).cve_id, "CVE-K2")
        self.assertEqual(priority_first([mid, top, _record("CVE-P3", self.MED)]).cve_id, "CVE-P1")
        self.assertIsNone(priority_first([top, _record("CVE-P4", self.CRIT)]))
        seed = patch_priority_seed([mid, top, _record("CVE-P3", self.MED)], random.Random(0))
        self.assertEqual(seed["gold"], label_gold("CVE-P1"))
        self.assertEqual(seed["difficulty"], "hard")

    def test_builder_mixes_tasks_and_is_deterministic(self):
        vectors = [self.CRIT, self.MED, self.HIGH, "CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H"]
        records = [
            _record(f"CVE-2025-{i:04d}", vectors[i % 4], kev_due=date(2025, 2, 1 + i) if i % 3 == 0 else None,
                    cwes=(f"CWE-{70 + i}",))
            for i in range(24)
        ]
        seeds = build_cve_seeds(records, n=12, seed=3)
        self.assertEqual(len(seeds), 12)
        self.assertEqual({s["topic"] for s in seeds}, set(CVE_TASKS))
        self.assertEqual(len({s["id"] for s in seeds}), 12)
        self.assertEqual([s["id"] for s in seeds], [s["id"] for s in build_cve_seeds(records, n=12, seed=3)])
        self.assertTrue(all(s["source"]["license"] == "us-gov-public-domain" for s in seeds))
        only = build_cve_seeds(records, n=5, tasks=["kev_status"])
        self.assertEqual({s["topic"] for s in only}, {"kev_status"})
        with self.assertRaisesRegex(ValueError, "unknown task kinds"):
            build_cve_seeds(records, n=1, tasks=["exploit"])


class WiringTests(unittest.TestCase):
    def test_taxonomy_topics_are_the_task_kinds(self):
        spec = domain_spec("cyber_cve")
        self.assertEqual((spec["mode"], tuple(spec["topics"])), ("template", CVE_TASKS))

    def test_cli_parses_the_cve_subcommand(self):
        args = build_parser().parse_args(["cve", "--start", "2025-01-01", "--end", "2025-03-31", "--offline", "--no-publish"])
        self.assertEqual((args.mode, args.domain, args.start, args.offline), ("cve", "cyber_cve", date(2025, 1, 1), True))

    def test_decontam_reads_capitalised_prompt_columns(self):
        self.assertEqual(extract_row_text({"URL": "u", "Question": "What is X?", "GT": "A"}), "What is X?")


if __name__ == "__main__":
    unittest.main()
