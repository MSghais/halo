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

    def test_reworded_template_is_a_near_duplicate(self):
        template = QUESTION.replace("Natalia", "Bella").replace("48", "11")
        self.assertEqual(self.index.match(template), [("gsm8k", 0, "near")])

    def test_one_shared_phrase_or_drawing_code_is_not_a_match(self):
        self.assertEqual(self.index.match("Natalia sold clips to 48 of her friends in April, and then"), [])
        self.assertFalse(self.index.add("boolq", 0, "is it true"))
        drawing = "[asy] draw(A--B--C--cycle); label(\"$A$\", A, SW); label(\"$B$\", B, NW); label(\"$C$\", C, NE); [/asy]"
        self.index.add("math_500", 1, f"Find the area of the triangle. {drawing}")
        self.assertEqual(self.index.match(f"An unrelated problem about a square. {drawing}"), [])

    def test_report_counts_rows_by_kind_and_benchmark(self):
        rows = [chat(QUESTION), chat("What is the capital of France?"),
                chat("Explain this.", QUESTION.replace("Natalia", "Bella").replace("48", "11"))]
        report = overlap_report(self.index, rows)
        self.assertEqual((report["rows_checked"], report["rows_exact"], report["rows_near"]), (3, 1, 1))
        self.assertEqual(report["by_benchmark"], {"gsm8k": 2})
        self.assertEqual([e["row"] for e in report["examples"]], [0, 2])


if __name__ == "__main__":
    unittest.main()
