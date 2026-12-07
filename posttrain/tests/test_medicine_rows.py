"""Medicine MCQ rows become messages, and unlabeled MedMCQA rows are dropped."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_CONVERT = Path(__file__).resolve().parents[1] / "datasets" / "convert.py"
_SPEC = importlib.util.spec_from_file_location("halo_convert", _CONVERT)
convert = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(convert)

_UTILS = Path(__file__).resolve().parents[1] / "hub" / "tasks" / "medicine" / "utils.py"
_USPEC = importlib.util.spec_from_file_location("medicine_task_utils", _UTILS)
utils = importlib.util.module_from_spec(_USPEC)
assert _USPEC.loader is not None
_USPEC.loader.exec_module(utils)


class MedicineRows(unittest.TestCase):
    def test_medqa_dict_options(self) -> None:
        row = {
            "question": "Which drug?",
            "options": {"A": "Ampicillin", "B": "Ceftriaxone", "C": "Doxycycline", "D": "Nitrofurantoin"},
            "answer_idx": "D",
        }
        messages = convert.med_medqa_to_messages(row)["messages"]
        self.assertIn("D. Nitrofurantoin", messages[0]["content"])
        self.assertEqual(messages[1]["content"], "D. Nitrofurantoin")
        self.assertEqual(utils.medqa_target(row), 3)

    def test_medqa_stringified_options(self) -> None:
        row = {
            "question": "Which drug?",
            "options": "{'A': 'Ampicillin', 'B': 'Ceftriaxone', 'C': 'Doxycycline', 'D': 'Nitrofurantoin'}",
            "answer_idx": "b",
        }
        self.assertEqual(utils.medqa_index(row), 1)

    def test_medmcqa_drops_unlabeled_test_row(self) -> None:
        row = {"question": "Q", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": -1, "exp": None}
        messages = convert.med_medmcqa_to_messages(row)["messages"]
        self.assertFalse(messages[1]["content"].strip())
        self.assertIsNone(utils.medmcqa_index(row))

    def test_medmcqa_keeps_explanation(self) -> None:
        row = {
            "question": "Q",
            "opa": "slow",
            "opb": "nodes",
            "opc": "saltatory",
            "opd": "myelin",
            "cop": 0,
            "exp": "Myelinated fibers are faster.",
        }
        assistant = convert.med_medmcqa_to_messages(row)["messages"][1]["content"]
        self.assertTrue(assistant.startswith("A. slow"))
        self.assertIn("Myelinated fibers are faster.", assistant)

    def test_french_set_match(self) -> None:
        doc = {
            "question": "Les chylomicrons :",
            "answer_a": "foie",
            "answer_b": "intestin",
            "answer_c": "B48",
            "answer_d": "E",
            "answer_e": "lipase",
            "correct_answers": [2, 3, 4],
        }
        messages = convert.med_frenchmedmcqa_to_messages(doc)["messages"]
        self.assertIn("C. B48", messages[1]["content"])
        self.assertNotIn("A. foie", messages[1]["content"])
        # Highest three scores are C, D, E (indices 2, 3, 4).
        scores = [(0.1, False), (0.2, False), (0.9, False), (0.8, False), (0.7, False)]
        self.assertEqual(utils.french_results(doc, scores)["acc"], 1.0)
        swapped = [(0.9, False), (0.2, False), (0.1, False), (0.8, False), (0.7, False)]
        self.assertEqual(utils.french_results(doc, swapped)["acc"], 0.0)


if __name__ == "__main__":
    unittest.main()
