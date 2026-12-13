"""Finance filings scorer and document-disjoint holdout."""

import json
import tempfile
import unittest
from pathlib import Path

from posttrain.datasets.finance_filings import split_rows
from posttrain.hub.tasks.finance.utils import answer_kind, extract_answer, normalize_answer, process_results


def _row(doc_id: str, question_type: str, gold: str, *, prose: bool = False) -> dict:
    qtype = "Trend_Analysis" if prose else question_type
    user = f"Excerpt from {doc_id}\n\nQuestion: what is the value?"
    assistant = f"Reasoning.\nAnswer: {gold}"
    return {
        "metadata": json.dumps({
            "file_path": doc_id,
            "question_type": qtype,
            "uuid": f"{doc_id}-{gold}",
            "company_name": "Acme",
            "year": 2024,
            "file_type": "10-K",
        }),
        "messages": json.dumps([
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]),
    }


class NormalizeAndScoreTests(unittest.TestCase):
    def test_matching_number_and_currency_formats(self):
        gold = {"answer": "$1,234.50"}
        self.assertEqual(normalize_answer("$1,234.50"), "1234.50")
        self.assertEqual(process_results(gold, ["1234.50"])["accuracy"], 1.0)
        self.assertEqual(process_results(gold, ["$1,234.50"])["accuracy"], 1.0)

    def test_wrong_number_with_matching_units_fails(self):
        gold = {"answer": "12.5%"}
        self.assertEqual(process_results(gold, ["12.6%"])["accuracy"], 0.0)

    def test_whitespace_and_casefold(self):
        gold = {"answer": "Net Income"}
        self.assertEqual(process_results(gold, ["  net   income  "])["accuracy"], 1.0)


class TrainedOutputScoreTests(unittest.TestCase):
    """The prompt asks for reasoning then ``Answer:``; only the answer line is scored."""

    def _score(self, gold: str, prediction: str) -> dict:
        return process_results({"answer": gold}, [prediction])

    def test_reasoning_then_answer_line_scores_the_answer(self):
        result = self._score("$0", "The sanction threshold is the same in both cases.\nAnswer: $0")
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["answer_found"], 1.0)

    def test_wrong_answer_after_reasoning_that_mentions_the_gold_fails(self):
        self.assertEqual(self._score("$0", "Not $0 here.\nAnswer: $300,000")["accuracy"], 0.0)

    def test_last_answer_line_wins_and_thinking_is_dropped(self):
        prediction = "<think>Answer: 7 maybe</think>Working.\nAnswer: 5\nAnswer: 3"
        self.assertEqual(self._score("3", prediction)["accuracy"], 1.0)
        self.assertEqual(extract_answer("**Answer:** Yes, it did.")[0], "Yes, it did.")

    def test_missing_answer_line_is_reported(self):
        result = self._score("3", "Three items in total")
        self.assertEqual((result["accuracy"], result["answer_found"]), (0.0, 0.0))

    def test_numeric_gold_matches_scale_words_and_accounting_negatives(self):
        self.assertEqual(self._score("$1.2 billion", "Answer: $1,200 million")["accuracy"], 1.0)
        self.assertEqual(self._score("55", "Answer: $55 million")["accuracy"], 1.0)
        self.assertEqual(self._score("$(55)", "Answer: -55")["accuracy"], 1.0)
        self.assertEqual(self._score("$(55)", "Answer: 55")["accuracy"], 0.0)

    def test_numeric_gold_sets_the_precision(self):
        self.assertEqual(self._score("12.5%", "Answer: 12.53%")["accuracy"], 1.0)
        self.assertEqual(self._score("12.53%", "Answer: 12.5%")["accuracy"], 0.0)
        self.assertEqual(self._score("12.5%", "Answer: 12.6%")["accuracy"], 0.0)

    def test_yes_no_gold_reads_the_yes_no_word(self):
        result = self._score("No", "Answer: No, they reported no material changes.")
        self.assertEqual((result["accuracy"], result["yes_no_accuracy"]), (1.0, 1.0))
        self.assertEqual(self._score("No", "Answer: Yes, they did.")["accuracy"], 0.0)

    def test_text_gold_stays_exact_match_and_reports_its_kind(self):
        gold = "Part II, Item 1 (Legal Proceedings)."
        self.assertEqual(self._score(gold, "Answer: Part II, Item 1 (Legal Proceedings)")["text_accuracy"], 1.0)
        self.assertEqual(self._score(gold, "Answer: Item 1 of Part II")["accuracy"], 0.0)

    def test_answer_kinds(self):
        kinds = {gold: answer_kind(gold) for gold in ("0 (or 0%)", "$(55)", "3 days", "No", "Part II, Item 1")}
        self.assertEqual(kinds, {
            "0 (or 0%)": "numeric", "$(55)": "numeric", "3 days": "numeric",
            "No": "yes_no", "Part II, Item 1": "text",
        })


class DocumentHoldoutTests(unittest.TestCase):
    def test_eval_documents_never_appear_in_train(self):
        rows = [
            _row("doc-a", "Numerical_Reasoning", "10"),
            _row("doc-a", "Ratio_Analysis", "0.5"),
            _row("doc-a", "Numerical_Reasoning", "prose-kept", prose=True),
            _row("doc-b", "Simple_Retrieval_Quantitative", "20"),
            _row("doc-b", "Complex_Retrieval", "alpha"),
            _row("doc-c", "Numerical_Reasoning", "30"),
            _row("doc-c", "Ratio_Analysis", "1.2"),
            _row("doc-d", "Simple_Retrieval_Qualitative", "beta"),
            _row("doc-d", "Numerical_Reasoning", "40"),
        ]
        train, eval_rows, report = split_rows(rows, min_eval_rows=3)
        heldout = set(report["heldout_documents"])
        self.assertGreaterEqual(len(eval_rows), 3)
        self.assertTrue(heldout)
        eval_docs = {row["doc_id"] for row in eval_rows}
        self.assertEqual(eval_docs, heldout)
        for row in eval_rows:
            self.assertIn(row["question_type"], {
                "Complex_Retrieval",
                "Simple_Retrieval_Quantitative",
                "Simple_Retrieval_Qualitative",
                "Numerical_Reasoning",
                "Ratio_Analysis",
            })
            self.assertNotIn("Reasoning.", row["answer"])
        # Every train message comes from a non-held-out document.
        train_text = "\n".join(turn["content"] for row in train for turn in row["messages"])
        for doc_id in heldout:
            self.assertNotIn(f"Excerpt from {doc_id}", train_text)

    def test_split_is_frozen_for_a_seed(self):
        rows = [
            _row(f"doc-{i}", "Numerical_Reasoning", str(i))
            for i in range(8)
        ]
        _, eval_a, report_a = split_rows(rows, min_eval_rows=3, seed="fixture-v1")
        _, eval_b, report_b = split_rows(rows, min_eval_rows=3, seed="fixture-v1")
        self.assertEqual(report_a["heldout_documents"], report_b["heldout_documents"])
        self.assertEqual([row["id"] for row in eval_a], [row["id"] for row in eval_b])

    def test_build_writes_disjoint_jsonl(self):
        from posttrain.datasets import finance_filings

        rows = [
            _row(f"doc-{i}", "Numerical_Reasoning", str(100 + i))
            for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            source.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            train_path = root / "train.jsonl"
            eval_path = root / "eval.jsonl"
            report_path = root / "report.json"
            report = finance_filings.build(
                source_path=source,
                train_path=train_path,
                eval_path=eval_path,
                report_path=report_path,
                min_eval_rows=2,
            )
            train_docs = {
                line
                for line in train_path.read_text().splitlines()
            }
            eval_docs = {json.loads(line)["doc_id"] for line in eval_path.read_text().splitlines()}
            self.assertEqual(eval_docs, set(report["heldout_documents"]))
            for doc_id in eval_docs:
                self.assertTrue(all(doc_id not in line for line in train_docs))


if __name__ == "__main__":
    unittest.main()
