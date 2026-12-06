"""Training rows that hold a benchmark item, whole or in part, must be reported."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))

from contamination import BenchmarkIndex, item_text, overlap_report  # noqa: E402

QUESTION = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many "
            "clips in May. How many clips did Natalia sell altogether in April and May?")


def chat(user, assistant="The answer is 72."):
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}],
            "source": "train_set"}


class ContaminationTests(unittest.TestCase):
    def setUp(self):
        self.index = BenchmarkIndex()
        self.assertTrue(self.index.add("gsm8k", 0, item_text({"question": QUESTION, "answer": "72"})))

    def test_exact_copy_survives_case_and_punctuation(self):
        hits = self.index.match("Solve: " + QUESTION.upper().replace(",", ""))
        self.assertEqual(hits, [("gsm8k", 0, "exact")])

    def test_shared_window_is_a_near_duplicate(self):
        partial = "Natalia sold clips to 48 of her friends in April and then she sold half as many pens"
        self.assertEqual(self.index.match(partial), [("gsm8k", 0, "near")])

    def test_unrelated_and_short_text_do_not_match(self):
        self.assertEqual(self.index.match("Natalia sold clips in April."), [])
        self.assertFalse(self.index.add("boolq", 0, "is it true"))

    def test_report_counts_rows_by_kind_and_benchmark(self):
        rows = [chat(QUESTION), chat("What is the capital of France?"),
                chat("Explain this.", "Natalia sold clips to 48 of her friends in April, and then she sold half")]
        report = overlap_report(self.index, rows)
        self.assertEqual((report["rows_checked"], report["rows_exact"], report["rows_near"]), (3, 1, 1))
        self.assertEqual(report["by_benchmark"], {"gsm8k": 2})
        self.assertEqual([e["row"] for e in report["examples"]], [0, 2])


if __name__ == "__main__":
    unittest.main()
