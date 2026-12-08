"""Synthetic data: role chain, checks, grounded gates, publish skip, ChatClient sampling."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from posttrain.providers import ChatClient, resolve_endpoint
from posttrain.synth.check import answers_match, check_template_answer, extract_final, normalize_answer
from posttrain.synth.config import apply_cli_overrides, load_config, resolve_roles
from posttrain.synth.grounded import generate_grounded, require_train_doc
from posttrain.synth.publish import dataset_card, publish_domain
from posttrain.synth.teachers import RoleClients
from posttrain.synth.template import generate_template
from posttrain.synth.writer import RunWriter
from posttrain.tests.test_aa_judge import FakeJudge
from posttrain.websearch import LicensePolicy, Page, SearchClient
from posttrain.websearch.types import SearchHit


class FakeCompleter:
    def __init__(self, replies: list[str], name: str = "fake"):
        self.replies = list(replies)
        self.name = name
        self.calls: list[list[dict]] = []

    def complete(self, prompt, **kwargs):
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        self.calls.append(messages)
        if not self.replies:
            raise RuntimeError(f"{self.name}: no replies left")
        return self.replies.pop(0)


class CheckTests(unittest.TestCase):
    def test_normalize_and_match(self):
        self.assertEqual(normalize_answer("  Yes. "), "yes")
        self.assertTrue(answers_match("Yes.", "yes"))
        self.assertEqual(extract_final("steps\nFinal: 42\n"), "42")
        self.assertTrue(check_template_answer("…\nFinal: 42", "42")["ok"])
        self.assertFalse(check_template_answer("no final", "42")["ok"])
        self.assertFalse(check_template_answer("Final: 41", "42")["ok"])
        self.assertFalse(check_template_answer("", "42")["ok"])

    def test_latex_and_scientific_numbers_match(self):
        self.assertTrue(answers_match(r"\(1.1\times 10^4\ \text{m}\)", "1.1e4 m"))
        self.assertTrue(check_template_answer("work\nFinal: 3.70e9 m", "3.7036e9 m")["ok"])
        self.assertFalse(answers_match(r"\(1.1\times 10^4\ \text{m}\)", "3.7036e9 m"))


class ConfigTests(unittest.TestCase):
    def test_roles_fall_back_to_all(self):
        cfg = load_config()
        roles = resolve_roles(cfg)
        self.assertEqual(cfg.roles["all"], "deepseek-v4-flash")
        self.assertEqual(roles["reasoning"].name, cfg.roles["all"])
        self.assertEqual(roles["answer"].name, cfg.roles["all"])
        for name in (
            "deepseek-v4-flash",
            "glm-5.4",
            "minimax-m3.1-flash",
            "inkling-2-small",
            "kimi-k3.1-pro",
            "deepseek-v3",
        ):
            self.assertEqual(cfg.model(name).provider, "nebius")

    def test_cli_overrides_split_roles(self):
        cfg = apply_cli_overrides(
            load_config(),
            reasoning_model="glm-5.4",
            answer_model="deepseek-v4-flash",
            n=50,
            no_publish=True,
        )
        roles = resolve_roles(cfg)
        self.assertEqual(roles["reasoning"].name, "glm-5.4")
        self.assertEqual(roles["answer"].name, "deepseek-v4-flash")
        self.assertEqual(cfg.limits.n, 50)
        self.assertFalse(cfg.publish.enabled)

    def test_unknown_model_fails(self):
        with self.assertRaisesRegex(ValueError, "not one of"):
            apply_cli_overrides(load_config(), model="nope")


class TemplateChainTests(unittest.TestCase):
    def test_matching_final_is_kept_without_gold_in_user(self):
        cfg = apply_cli_overrides(load_config(), n=1, samples=1, no_publish=True)
        reason = FakeCompleter(["Because energy.\nFinal: 42"], "one")
        roles = RoleClients(
            specs=resolve_roles(cfg),
            clients={"question": reason, "reasoning": reason, "answer": reason},
            temperature=0.7,
            max_tokens=128,
        )
        seeds = [
            {
                "id": "phys-00000",
                "question": "What is two times twenty-one?",
                "gold": "42",
                "source": {"hub": "test", "license": "apache-2.0"},
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            writer = RunWriter.open("physics", root=Path(tmp))
            with writer:
                summary = generate_template(
                    domain="physics", cfg=cfg, roles=roles, writer=writer, seeds=seeds
                )
            train = [json.loads(l) for l in writer.train_path.read_text().splitlines() if l]
            side = [json.loads(l) for l in writer.sidecar_path.read_text().splitlines() if l]
        self.assertEqual(summary["kept"], 1)
        self.assertEqual(train[0]["messages"][0]["content"], "What is two times twenty-one?")
        self.assertNotIn("42", train[0]["messages"][0]["content"])
        # Gold is shown to the teacher prompt, not to the student user turn.
        self.assertIn("42", reason.calls[0][-1]["content"])
        self.assertTrue(side[0]["kept"])

    def test_mismatch_is_sidecar_only(self):
        cfg = apply_cli_overrides(load_config(), n=1, samples=1, no_publish=True)
        reason = FakeCompleter(["Final: wrong"], "one")
        roles = RoleClients(
            specs=resolve_roles(cfg),
            clients={"question": reason, "reasoning": reason, "answer": reason},
            temperature=0.7,
            max_tokens=128,
        )
        seeds = [{"id": "phys-00000", "question": "Q?", "gold": "42", "source": {}}]
        with tempfile.TemporaryDirectory() as tmp:
            writer = RunWriter.open("physics", root=Path(tmp))
            with writer:
                generate_template(domain="physics", cfg=cfg, roles=roles, writer=writer, seeds=seeds)
            train_text = writer.train_path.read_text()
            side = [json.loads(l) for l in writer.sidecar_path.read_text().splitlines() if l]
        self.assertEqual(train_text.strip(), "")
        self.assertFalse(side[0]["kept"])

    def test_split_roles_call_each_model(self):
        cfg = apply_cli_overrides(
            load_config(),
            reasoning_model="glm-5.4",
            answer_model="deepseek-v4-flash",
            n=1,
            no_publish=True,
        )
        reasoning = FakeCompleter(["Worked steps only."], "r")
        answer = FakeCompleter(["Final: 7"], "a")
        specs = resolve_roles(cfg)
        roles = RoleClients(
            specs=specs,
            clients={"question": reasoning, "reasoning": reasoning, "answer": answer},
            temperature=0.5,
            max_tokens=64,
        )
        seeds = [{"id": "phys-00000", "question": "3+4?", "gold": "7", "source": {}}]
        with tempfile.TemporaryDirectory() as tmp:
            writer = RunWriter.open("physics", root=Path(tmp))
            with writer:
                generate_template(domain="physics", cfg=cfg, roles=roles, writer=writer, seeds=seeds)
            side = [json.loads(l) for l in writer.sidecar_path.read_text().splitlines() if l]
            train = [json.loads(l) for l in writer.train_path.read_text().splitlines() if l]
        self.assertEqual(len(reasoning.calls), 1)
        self.assertEqual(len(answer.calls), 1)
        self.assertEqual(side[0]["teachers"]["reasoning"]["name"], "glm-5.4")
        self.assertEqual(side[0]["teachers"]["answer"]["name"], "deepseek-v4-flash")
        self.assertIn("Worked steps only.", train[0]["messages"][1]["content"])
        self.assertIn("Final: 7", train[0]["messages"][1]["content"])
        self.assertIn("Target answer", reasoning.calls[0][-1]["content"])

    def test_missing_final_triggers_follow_up(self):
        cfg = apply_cli_overrides(load_config(), n=1, samples=1, no_publish=True)
        # First reply has no Final:; follow-up uses the answer role (same client).
        reason = FakeCompleter(["Long reasoning without an ending.", "Final: 9"], "one")
        roles = RoleClients(
            specs=resolve_roles(cfg),
            clients={"question": reason, "reasoning": reason, "answer": reason},
            temperature=0.4,
            max_tokens=128,
        )
        seeds = [{"id": "phys-00000", "question": "3*3?", "gold": "9", "source": {}}]
        with tempfile.TemporaryDirectory() as tmp:
            writer = RunWriter.open("physics", root=Path(tmp))
            with writer:
                summary = generate_template(
                    domain="physics", cfg=cfg, roles=roles, writer=writer, seeds=seeds
                )
            train = [json.loads(l) for l in writer.train_path.read_text().splitlines() if l]
        self.assertEqual(summary["kept"], 1)
        self.assertEqual(len(reason.calls), 2)
        self.assertIn("Final: 9", train[0]["messages"][1]["content"])


class GroundedTests(unittest.TestCase):
    def test_holdout_doc_refused(self):
        with self.assertRaisesRegex(ValueError, "holdout"):
            require_train_doc("insurance", "franchise_annexe", set())

    def test_bad_span_dropped_good_row_kept(self):
        cfg = apply_cli_overrides(load_config(), n=2, samples=1, no_publish=True)
        # First seed: invent a span not in the excerpt → reject.
        # Second: use a real substring → keep.
        excerpt = "## AURORA-CG-§1 — Objet\n\nLe contrat couvre le logement déclaré."
        good_span = "Le contrat couvre le logement déclaré."
        bad = {
            "id": "ins-sy-0000",
            "domain": "insurance",
            "doc_id": "conditions_generales",
            "label_type": "answer",
            "persona": "conformite",
            "citation_id": "AURORA-CG-§1",
            "support_span": "texte inventé absent",
            "excerpt": excerpt,
            "question": "Selon AURORA-CG-§1, quelle est la règle ?",
            "source": {"doc_id": "conditions_generales"},
        }
        good = {
            **bad,
            "id": "ins-sy-0001",
            "support_span": good_span,
        }
        # Teacher returns a verify-passing answer for both; check_row still gates on span.
        reply = f"D'après AURORA-CG-§1: {good_span}"
        completer = FakeCompleter([reply, reply])
        roles = RoleClients(
            specs=resolve_roles(cfg),
            clients={"question": completer, "reasoning": completer, "answer": completer},
            temperature=0.7,
            max_tokens=256,
        )
        with tempfile.TemporaryDirectory() as tmp:
            writer = RunWriter.open("insurance", root=Path(tmp))
            with writer:
                summary = generate_grounded(
                    domain="insurance",
                    doc_id="conditions_generales",
                    cfg=cfg,
                    roles=roles,
                    writer=writer,
                    seeds=[bad, good],
                )
            train = [json.loads(l) for l in writer.train_path.read_text().splitlines() if l]
            side = [json.loads(l) for l in writer.sidecar_path.read_text().splitlines() if l]
        self.assertEqual(summary["kept"], 1)
        self.assertFalse(side[0]["kept"])
        self.assertTrue(side[1]["kept"])
        self.assertEqual(train[0]["id"], "ins-sy-0001")

    def test_non_allowlisted_url_never_becomes_seed(self):
        class FakeBackend:
            name = "fake"

            @property
            def usage(self):
                return {"calls": 0, "credits": 0}

            def search(self, query, *, max_results, domains, depth):
                return [
                    SearchHit("https://blog.example.com/x", "X", "s", 0.9),
                    SearchHit("https://www.legifrance.gouv.fr/y", "Y", "s", 0.8),
                ]

            def extract(self, urls, *, depth):
                return [
                    Page(u, "t", f"# {u}\n\nCorps.", "fake", "t", "h" * 64) for u in urls
                ]

        client = SearchClient(FakeBackend(), cache_dir=None, policy=LicensePolicy({"legifrance.gouv.fr": "etalab"}))
        from posttrain.synth.grounded import fetch_web_seeds

        seeds = fetch_web_seeds(
            domain="insurance", query="assurance", max_pages=5, search_client=client
        )
        self.assertEqual(len(seeds), 1)
        self.assertIn("legifrance.gouv.fr", seeds[0]["source"]["url"])


class PublishTests(unittest.TestCase):
    def test_skipped_when_disabled(self):
        cfg = apply_cli_overrides(load_config(), no_publish=True)
        with tempfile.TemporaryDirectory() as tmp:
            train = Path(tmp) / "train.jsonl"
            side = Path(tmp) / "sidecar.jsonl"
            train.write_text("{}\n", encoding="utf-8")
            side.write_text("{}\n", encoding="utf-8")
            got = publish_domain(
                domain="physics",
                mode="template",
                train_path=train,
                sidecar_path=side,
                settings=cfg.publish,
                teachers=["deepseek-v3"],
                source_note="test",
                n_kept=1,
            )
        self.assertEqual(got["status"], "skipped")

    def test_skips_empty_train_to_protect_viewer(self):
        cfg = load_config()
        self.assertTrue(cfg.publish.private)
        with tempfile.TemporaryDirectory() as tmp:
            train = Path(tmp) / "train.jsonl"
            side = Path(tmp) / "sidecar.jsonl"
            train.write_text("", encoding="utf-8")
            side.write_text("{}\n", encoding="utf-8")
            got = publish_domain(
                domain="physics",
                mode="template",
                train_path=train,
                sidecar_path=side,
                settings=cfg.publish,
                teachers=["deepseek-v4-flash"],
                source_note="WebInstruct",
                n_kept=0,
                token="hf_test",
            )
        self.assertEqual(got["status"], "skipped")
        self.assertIn("empty", got["reason"])

    def test_fake_hub_uploads_card_and_train(self):
        class FakeHub:
            def __init__(self):
                self.files: list[tuple[str, str]] = []
                self.visibility: tuple | None = None

            def whoami(self):
                return {"name": "tester"}

            def create_repo(self, repo_id, *, repo_type, private, exist_ok):
                self.repo = (repo_id, repo_type, private)

            def update_repo_settings(self, repo_id, *, private, repo_type):
                self.visibility = (repo_id, private, repo_type)

            def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
                self.files.append((path_in_repo, Path(path_or_fileobj).read_text(encoding="utf-8")))

        hub = FakeHub()
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            train = Path(tmp) / "train.jsonl"
            side = Path(tmp) / "sidecar.jsonl"
            train.write_text(
                '{"id":"phys-00000","messages":[{"role":"user","content":"q"},'
                '{"role":"assistant","content":"Final: 1"}]}\n',
                encoding="utf-8",
            )
            side.write_text("{}\n", encoding="utf-8")
            got = publish_domain(
                domain="physics",
                mode="template",
                train_path=train,
                sidecar_path=side,
                settings=cfg.publish,
                teachers=["deepseek-v4-flash"],
                source_note="WebInstruct",
                n_kept=3,
                token="hf_test",
                api=hub,
            )
        self.assertEqual(got["repo_id"], "tester/halo-synth-physics")
        self.assertEqual(hub.repo[2], True)  # private by default
        self.assertEqual(hub.visibility, ("tester/halo-synth-physics", True, "dataset"))
        paths = {p for p, _ in hub.files}
        self.assertIn("README.md", paths)
        self.assertIn("data/train.jsonl", paths)
        self.assertIn("sidecar.jsonl", paths)
        card = next(body for p, body in hub.files if p == "README.md")
        self.assertIn("White Circle Halo Competition", card)
        self.assertIn("configs:", card)
        self.assertIn("path: data/train.jsonl", card)
        self.assertIn("num_examples: 3", card)
        self.assertIn("halo-competition", dataset_card(
            domain="physics", mode="template", teachers=["deepseek-v4-flash"], source_note="x", n_kept=1
        ))


class ChatClientSamplingTests(unittest.TestCase):
    def test_sends_temperature_only_when_given(self):
        fake = FakeJudge(["a", "b"])
        self.addCleanup(fake.close)
        endpoint = resolve_endpoint(
            "openai", model="m", base_url=fake.env["JUDGE_BASE_URL"], api_key="k", env={}
        )
        client = ChatClient(endpoint)
        client.complete("p")
        client.complete("p", temperature=0.7, max_tokens=64)
        self.assertNotIn("temperature", fake.requests[0])
        self.assertNotIn("max_tokens", fake.requests[0])
        self.assertEqual(fake.requests[1]["temperature"], 0.7)
        self.assertEqual(fake.requests[1]["max_tokens"], 64)


if __name__ == "__main__":
    unittest.main()
