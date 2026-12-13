"""Source and prompt overlap across training and evaluation."""

import unittest

from posttrain.synth.isolation import Isolation, source_group


class IsolationTests(unittest.TestCase):
    def test_partial_cve_intersection_and_inline_identifier(self):
        guard = Isolation([{"source": {"cve_ids": ["CVE-2024-1111", "CVE-2024-2222"]}}])
        for seed in (
            {"source": {"cve_ids": ["CVE-2024-3333", "cve-2024-1111"]}},
            {"question": "Classify the impact in CVE-2024-2222."},
        ):
            self.assertEqual(guard.check(seed)["detail"], "source_group_overlap")
        self.assertTrue(guard.check({"cve_id": "CVE-2024-3333"})["ok"])

    def test_new_question_same_document_or_incident(self):
        guard = Isolation([{"source": {"doc_id": "Report-1"}, "incident_id": 25}])
        for seed in ({"document_id": "report-1"}, {"source": {"incident_id": "25"}}):
            self.assertFalse(guard.check(seed)["ok"])
        self.assertTrue(guard.check({"source": {"doc_id": "other"}})["ok"])

    def test_web_page_number_is_local_to_query(self):
        first = {"doc_id": "web_0", "source": {"url": "https://example.org/a#one"}}
        guard = Isolation([first])
        self.assertFalse(guard.check({"source": {"url": "https://example.org/a#two"}})["ok"])
        self.assertTrue(guard.check({"doc_id": "web_0", "source": {"url": "https://example.org/b"}})["ok"])

    def test_original_problem_and_rewritten_prompt(self):
        original = "Which documents support the approved reimbursement request?"
        guard = Isolation([{"messages": [{"role": "user", "content": original}]}])
        rewrite = {"original_question": original, "question": "Justify the reimbursement."}
        self.assertEqual(source_group(rewrite), source_group({"question": original}))
        self.assertEqual(guard.check(rewrite)["detail"], "exact_overlap")
        self.assertEqual(guard.check({"Question": original.upper()})["detail"], "exact_overlap")
        edited = {"question": "Which documents support the approved reimbursement claim?"}
        self.assertEqual(guard.check(edited)["detail"], "near_overlap")

    def test_provenance_carries_over_without_text(self):
        held = {"source": {"doc_id": "bank-fr"}}
        guard = Isolation([{"source_group_id": source_group(held)}])
        self.assertFalse(guard.check(held)["ok"])
        self.assertTrue(guard.check({"question": "New problem"})["ok"])

    def test_bad_holdout_fails_loudly(self):
        for rows in ([], [{}], [{"question": " "}], [{"source": "bad"}], [{"doc_id": {}}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                Isolation(rows)
