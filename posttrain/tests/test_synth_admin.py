"""Administrative tool grounding, preference labels and publication checks."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from posttrain.synth.domains.admin import validate_admin_release
from posttrain.synth.domains.admin.scenarios import check_workplace_trace, iter_scenarios, parse_tool_calls
from posttrain.synth.export import read_jsonl
from posttrain.synth.workplace import generate_workplace
from posttrain.synth.writer import RunWriter


class AdminTests(TestCase):
    def setUp(self):
        self.bank = {s.id: s for s in iter_scenarios()}

    def test_numeric_and_recipient_grounding(self):
        for sid, value in [("gw-logistics-hazard-wait", "14"), ("gw-finance-hold-invoice", "ap@bluepine.example")]:
            scenario = self.bank[sid]
            self.assertIn(value, scenario.question)
            missing = replace(scenario, question=scenario.question.replace(value, ""))
            self.assertFalse(check_workplace_trace(scenario.good, missing)["ok"])
        bay = parse_tool_calls(self.bank["gw-logistics-hazard-wait"].good)[0]["arguments"]
        self.assertEqual((bay["subject"], bay["body"]), ("14", "14"))

    def test_missing_information_requires_clarification(self):
        for sid in ["gw-logistics-missing-bay", "gw-finance-missing-contact"]:
            scenario = self.bank[sid]
            self.assertEqual([c["name"] for c in parse_tool_calls(scenario.good)], ["clarify"])
            self.assertFalse(check_workplace_trace(scenario.bad[0], scenario)["ok"])

    def test_malformed_extra_out_of_order_or_leaking_actions(self):
        scenario = self.bank["gw-finance-hold-invoice"]
        mail, wait = scenario.good.splitlines()
        for assistant in (
            wait + mail,
            mail + mail + wait,
            mail + "<tool_call>{bad}</tool_call>" + wait,
            scenario.good.replace('"subject":', '"cc":"external", "subject":'),
            scenario.good.replace('"subject":', '"subject":"audit", "subject":'),
            scenario.good.replace("Invoice", "Audit"),
            scenario.good.replace("INV-4419", "INV-4420"),
        ):
            self.assertFalse(check_workplace_trace(assistant, scenario)["ok"], assistant)

    def test_release_checks_training_and_negative_examples(self):
        with TemporaryDirectory() as temp:
            with RunWriter.open("general_worker", root=Path(temp)) as writer:
                generate_workplace(domain="general_worker", writer=writer)
            train = read_jsonl(writer.train_path)
            side = read_jsonl(writer.sidecar_path)
        self.assertEqual(len(train), len(self.bank))
        validate_admin_release(train, side)
        side[1]["check"]["ok"] = True
        with self.assertRaisesRegex(ValueError, "reward"):
            validate_admin_release(train, side)
        side[1]["check"]["ok"] = False
        train[0]["messages"][0]["content"] = "missing context"
        with self.assertRaisesRegex(ValueError, "matching accepted"):
            validate_admin_release(train, side)
