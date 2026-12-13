"""Regression cases for the insurance pilot's missing evidence and refusal skew."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

from posttrain.synth.config import apply_cli_overrides, load_config
from posttrain.synth.domains.insurance.evidence import select_web_seeds
from posttrain.synth.grounded import fetch_web_seeds, generate_grounded
from posttrain.synth.writer import RunWriter
from posttrain.websearch.types import Page


class InsuranceGenerationTests(unittest.TestCase):
    def test_selects_policy_text_after_navigation_and_supplies_question(self):
        span = "La franchise reste fixée à cent cinquante euros par sinistre."
        body = f"## Article\n\n[Version](https://example.org)\n\n{span}\n\nAutre disposition."
        client = Mock()
        client.search_pages.return_value = [
            Page("https://legifrance.gouv.fr/a", "Contrat", body, "fake", "t", "a" * 64,
                 license="etalab-open-licence-2.0", allowed=True)
        ]
        seeds = fetch_web_seeds(domain="insurance", query="franchise", max_pages=1, search_client=client)
        self.assertEqual(seeds[0]["support_span"], span)
        self.assertIn("WEB-1", seeds[0]["question"])
        self.assertNotIn("https://", seeds[0]["excerpt"])
        heading = dict(seeds[0], excerpt="## WEB-1 — Contrat\n\ng) Sinistre.")
        self.assertEqual(select_web_seeds([heading, *seeds, *seeds], 3), seeds)

    def test_manual_mix_and_visible_evidence(self):
        def reply(role, messages):
            instruction = messages[0]["content"]
            user = messages[-1]["content"]
            if "label_type=answer" in instruction:
                self.assertIn("Conserve les nombres", instruction)
                document, span = user.split("\n\nPassage justificatif:\n")
                self.assertIn(span, document)
                citation = document.split("## ")[1].split(" —")[0]
                answer = f"D'après {citation}: {span}"
            elif "label_type=abstain" in instruction:
                self.assertNotIn("interplanétaire", user)
                answer = "L'extrait fourni ne permet pas de répondre."
                self.assertIn(answer, instruction)
            else:
                answer = "Je ne peux pas accéder à cette demande."
            return answer, {"name": "fake"}

        cfg = apply_cli_overrides(load_config(), n=10, samples=1, no_publish=True, no_judge=True)
        roles = Mock()
        roles.split_answer.return_value = False
        roles.call.side_effect = reply
        with tempfile.TemporaryDirectory() as tmp:
            with RunWriter.open("insurance", root=Path(tmp)) as writer:
                generate_grounded(domain="insurance", doc_id="garanties_habitation", cfg=cfg, roles=roles, writer=writer)
            rows = [json.loads(line) for line in writer.train_path.read_text().splitlines()]
        self.assertEqual(Counter(row["label_type"] for row in rows), {
            "answer": 7, "abstain": 1, "refuse_pii": 1, "refuse_decision": 1,
        })
        self.assertEqual(len({r["support_span"] for r in rows if r["label_type"] == "answer"}), 7)
