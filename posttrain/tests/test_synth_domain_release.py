"""Regression cases for previously accepted but unsuitable training messages."""

import random
import unittest

from posttrain.datasets.fr_regulated.build_examples import slim_row
from posttrain.synth.check import check_template_answer
from posttrain.synth.domains.cyber.controls import Control, check_control_explanation, family_choice_seed
from posttrain.synth.domains.insurance.release import validate_insurance_release
from posttrain.synth.release import validate_template_release


def insurance_pair(i, label="answer"):
    citation = f"HAB-§{i}"
    span = "La franchise est de cent euros."
    answer = f"D'après {citation}: {span}" if label == "answer" else "Je ne peux pas approuver la demande."
    side = {
        "id": str(i), "persona": "conformite", "excerpt": f"## {citation} — Franchise\n\n{span}",
        "citation_id": citation, "support_span": span if label == "answer" else "",
        "question": "Quelle franchise ?" if label == "answer" else "Approuvez-vous ma demande ?",
        "assistant": answer, "label_type": label, "kept": True,
        "check": {"ok": True, "label": {"ok": True, "behavior": label}},
    }
    row = slim_row(
        rid=str(i), domain="insurance", split="train", doc_id="garanties_habitation", label_type=label,
        persona=side["persona"], citation_ids=[citation], support_span=side["support_span"],
        excerpt=side["excerpt"], question=side["question"], answer=answer,
    )
    return row, side


class DomainReleaseTests(unittest.TestCase):
    def test_refusal_skew_and_tampered_answer(self):
        rows, side = zip(*(insurance_pair(i, "answer" if i else "refuse_decision") for i in range(4)))
        validate_insurance_release(rows, side)
        with self.assertRaisesRegex(ValueError, "at most 25%"):
            validate_insurance_release(rows[:2], side[:2])
        rows[1]["messages"][1]["content"] = "D'après HAB-§1: La franchise est de cinq cents euros."
        with self.assertRaisesRegex(ValueError, "matching insurance"):
            validate_insurance_release(rows, side)
        side[1]["assistant"] = rows[1]["messages"][1]["content"]
        with self.assertRaisesRegex(ValueError, "unsupported insurance claim"):
            validate_insurance_release(rows, side)

    def test_explanation_requires_requirement_evidence(self):
        controls = [Control("CP-9", "Backup", family, "Back up system documentation.", None)
                    for family in ("Contingency Planning", "Access Control", "Maintenance", "Training")]
        seed = family_choice_seed(controls[0], controls, random.Random(0), {})
        question, gold = seed["question"], seed["gold"]
        self.assertIn("Evidence:", question)
        final = "Final: " + gold.removeprefix("label:")
        explanation = "Explanation: Backups allow operators to recover system documentation."
        for quote, expected in [("system documentation", True), ("Access Control", False)]:
            answer = f"Evidence: {quote}\n{explanation}\n{final}"
            result = check_control_explanation(question, answer, check_template_answer(answer, gold))
            self.assertEqual(result["ok"], expected)

    def test_old_judge_verdict_cannot_authorize_bad_rows(self):
        for domain, question, gold, answer in [
            ("math", "What proportion of the minimum-variance portfolio goes in B?", "85.39%", "Final: 26.42%"),
            ("cyber_controls", "Which family?", "label:D", "Final: D"),
        ]:
            side = {"id": "test", "mode": "template", "question": question, "gold": gold, "assistant": answer,
                    "kept": True, "check": {"ok": True, "judge": {"ok": True}}}
            row = {"id": "test", "messages": [
                {"role": "user", "content": question}, {"role": "assistant", "content": answer},
            ]}
            with self.subTest(domain=domain), self.assertRaisesRegex(ValueError, "failed validation"):
                validate_template_release(domain, [row], [side])
