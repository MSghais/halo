"""Finance filings scorer and document-disjoint holdout."""

import json
import tempfile
import unittest
from pathlib import Path

from posttrain.datasets.finance_filings import split_rows
from posttrain.hub.tasks.finance.utils import normalize_answer, process_results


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
