"""Cyber family: ATT&CK and SP 800-53 seeds, pinned catalogs, label seeds and the family Hub layout."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from posttrain.synth.check import gold_answer, label_gold
from posttrain.synth.config import load_config
from posttrain.synth.domains.cyber.attack import (
    ATTACK_TASKS,
    build_attack_seeds,
    clean_text,
    mitigation_choice_seed,
    parse_attack,
    technique_choice_seed,
)
from posttrain.synth.domains.cyber.controls import (
    CONTROL_TASKS,
    Control,
    build_control_seeds,
    enhancement_parent_seed,
    family_choice_seed,
    parse_controls,
)
from posttrain.synth.domains.cyber.sources import CATALOG_SOURCES
from posttrain.synth.generate import build_parser
from posttrain.synth.label_seeds import lettered_options, take_in_turn
from posttrain.synth.meta import domain_spec, load_taxonomy
from posttrain.synth.publish import (
    HubLayout,
    build_license_notice,
    merge_eval_rows,
    publish_domain,
    resolve_hub_layout,
)
from posttrain.websearch import LicensePolicy
from posttrain.websearch.catalogs import PinnedCatalog, load_catalog

SOURCE = {"hub": "test", "license": "test-licence"}


def _ref(attack_id):
    return [{"source_name": "mitre-attack", "external_id": attack_id}]


def _bundle():
    tactics = ["execution", "persistence", "discovery", "collection", "exfiltration"]
    objects = [
        {"type": "x-mitre-tactic", "id": f"x-mitre-tactic--{t}", "x_mitre_shortname": t, "name": t.title()} for t in tactics
    ]
    for i in range(8):
        objects.append({
            "type": "attack-pattern", "id": f"attack-pattern--{i}", "name": f"Technique Name {i}",
            "external_references": _ref(f"T10{i:02d}"),
            "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": tactics[i % 2]}],
            "description": f"Adversaries may use Technique Name {i} (T10{i:02d}) via <code>tool</code> [docs](https://x). (Citation: Report)",
        })
    objects.append({"type": "attack-pattern", "id": "attack-pattern--old", "name": "Old", "x_mitre_deprecated": True,
                    "external_references": _ref("T1999"), "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "execution"}],
                    "description": "Old."})
    for i in range(6):
        objects.append({"type": "course-of-action", "id": f"course-of-action--{i}", "name": f"Mitigation {i}", "external_references": _ref(f"M10{i:02d}")})
    objects.append({"type": "course-of-action", "id": "course-of-action--legacy", "name": "Legacy", "external_references": _ref("T1174")})
    objects.append({"type": "relationship", "relationship_type": "mitigates", "source_ref": "course-of-action--0", "target_ref": "attack-pattern--0"})
    objects.append({"type": "relationship", "relationship_type": "mitigates", "source_ref": "course-of-action--legacy", "target_ref": "attack-pattern--0"})
    return {"type": "bundle", "objects": objects}


def _control(label, title, statement, *, enhancements=(), withdrawn=False):
    props = [{"name": "label", "value": label}, {"name": "label", "value": label.replace("-", "-0"), "class": "zero-padded"}]
    if withdrawn:
        props.append({"name": "status", "value": "withdrawn"})
    parts = [{"name": "statement", "prose": statement}] if statement else []
    return {"id": label.lower(), "title": title, "props": props, "parts": parts, "controls": list(enhancements)}


def _oscal():
    groups = []
    for fam, prefix in (("Access Control", "AC"), ("Audit and Accountability", "AU"), ("Contingency Planning", "CP"), ("Incident Response", "IR")):
        controls = [_control(f"{prefix}-1", "Policy and Procedures", "Develop policy.")]
        for k in range(2, 7):
            enh = [_control(f"{prefix}-{k}(1)", f"Enh {prefix}-{k}", f"Extend {prefix}-{k} with {{{{ insert: param, p_{k} }}}} checks.")]
            controls.append(_control(f"{prefix}-{k}", f"{fam} control {k}", f"Do {prefix}-{k} task {{{{ insert: param, x }}}}.", enhancements=enh))
        controls.append(_control(f"{prefix}-9", "Withdrawn", "Gone.", withdrawn=True))
        groups.append({"id": prefix.lower(), "title": fam, "controls": controls})
    return {"catalog": {"groups": groups}}


class AttackTests(unittest.TestCase):
    def test_parse_keeps_live_objects_and_cleans_prose(self):
        catalog = parse_attack(_bundle())
        self.assertEqual(len(catalog.techniques), 8)
        self.assertNotIn("T1999", [t.attack_id for t in catalog.techniques])
        self.assertNotIn("course-of-action--legacy", catalog.mitigations)
        self.assertEqual(catalog.mitigated_by["attack-pattern--0"], frozenset({"course-of-action--0"}))
        self.assertEqual(clean_text("Run <code>x</code> [y](https://z) (Citation: A B)."), "Run x y.")

    def test_technique_question_hides_its_answer(self):
        catalog = parse_attack(_bundle())
        technique = catalog.techniques[3]
        seed = technique_choice_seed(technique, catalog, random.Random(0), SOURCE)
        stem = seed["question"].split("Which MITRE")[0]
        self.assertNotIn(technique.name, stem)
        self.assertNotIn(technique.attack_id, stem)
        letter = gold_answer(seed["gold"])
        self.assertIn(f"\n{letter}. {technique.attack_id} {technique.name}\n", seed["question"])

    def test_mitigation_options_hold_exactly_one_mapped_mitigation(self):
        catalog = parse_attack(_bundle())
        seed = mitigation_choice_seed(catalog.techniques[0], catalog, random.Random(1), SOURCE)
        letter = gold_answer(seed["gold"])
        self.assertIn(f"\n{letter}. M1000 Mitigation 0\n", seed["question"])
        self.assertEqual(seed["question"].count("M1000"), 1)
        self.assertIsNone(mitigation_choice_seed(catalog.techniques[1], catalog, random.Random(1), SOURCE))

    def test_builder_covers_every_kind(self):
        seeds = build_attack_seeds(_bundle(), n=6, seed=0, source=SOURCE)
        self.assertEqual({s["topic"] for s in seeds}, set(ATTACK_TASKS))
        self.assertTrue(all(s["source"] == SOURCE for s in seeds))


class ControlTests(unittest.TestCase):
    def test_parse_skips_withdrawn_and_fills_parameters(self):
        controls = parse_controls(_oscal())
        labels = {c.label for c in controls}
        self.assertNotIn("AC-9", labels)
        self.assertIn("AC-2(1)", labels)
        ac2 = next(c for c in controls if c.label == "AC-2")
        self.assertEqual(ac2.statement, "Do AC-2 task [organization-defined value].")
        self.assertEqual(next(c for c in controls if c.label == "AC-2(1)").parent, "AC-2")

    def test_clause_reference_preserves_letter_and_other_controls(self):
        control = Control("MP-4", "Storage", "Media Protection", "See MP-4a, MP-4 and MP-40.", None)
        seed = family_choice_seed(control, parse_controls(_oscal()), random.Random(0), SOURCE)
        self.assertIn("See clause (a) of this control, [this control] and MP-40.", seed["question"])
        self.assertTrue(seed["question"].endswith("\nFinal: <letter>"))

    def test_family_question_skips_policy_controls_and_hides_the_label(self):
        controls = parse_controls(_oscal())
        policy = next(c for c in controls if c.label == "AU-1")
        self.assertIsNone(family_choice_seed(policy, controls, random.Random(0), SOURCE))
        seed = family_choice_seed(next(c for c in controls if c.label == "AU-3"), controls, random.Random(0), SOURCE)
        self.assertNotIn("AU-3", seed["question"])
        self.assertIn(f"\n{gold_answer(seed['gold'])}. Audit and Accountability\n", seed["question"])

    def test_enhancement_parent_gold_and_masking(self):
        controls = parse_controls(_oscal())
        enh = next(c for c in controls if c.label == "CP-4(1)")
        seed = enhancement_parent_seed(enh, controls, random.Random(0), SOURCE)
        stem = seed["question"].split("Which base control")[0]
        self.assertNotIn("CP-4", stem)
        self.assertIn(f"\n{gold_answer(seed['gold'])}. CP-4 Contingency Planning control 4\n", seed["question"])

    def test_builder_covers_every_kind(self):
        seeds = build_control_seeds(_oscal(), n=6, seed=0, source=SOURCE)
        self.assertEqual({s["topic"] for s in seeds}, set(CONTROL_TASKS))


class LabelSeedTests(unittest.TestCase):
    def test_options_need_three_distinct_distractors(self):
        listing, letter = lettered_options("right", ["a", "b", "c"], random.Random(0))
        self.assertIn(f"{letter}. right", listing)
        for bad in (["a", "b"], ["a", "a", "b"], ["a", "b", "right"]):
            with self.assertRaises(ValueError):
                lettered_options("right", bad, random.Random(0))

    def test_take_in_turn_drops_a_kind_that_runs_dry(self):
        def gen(prefix, k):
            yield from ({"id": f"{prefix}{i}"} for i in range(k))

        seeds = take_in_turn({"a": gen("a", 1), "b": gen("b", 5)}, n=4, tasks=["a", "b"], known_tasks=["a", "b"])
        self.assertEqual([s["id"] for s in seeds], ["a0", "b0", "b1", "b2"])
        with self.assertRaisesRegex(ValueError, "unknown task kinds"):
            take_in_turn({}, n=1, tasks=["x"], known_tasks=["a"])


class CatalogFetchTests(unittest.TestCase):
    PINNED = PinnedCatalog("cat", "https://attack.mitre.org/", "https://raw.example.com/cat.json")

    def test_licence_comes_from_the_publisher_page_and_cache_pins_the_data(self):
        calls = []
        policy = LicensePolicy({"attack.mitre.org": "mitre-attack-terms-of-use"})
        with tempfile.TemporaryDirectory() as tmp:
            first = load_catalog(self.PINNED, get=lambda url: calls.append(url) or {"v": 1}, policy=policy, cache_dir=Path(tmp))
            again = load_catalog(self.PINNED, get=lambda url: {"v": 2}, policy=policy, cache_dir=Path(tmp), offline=True)
        self.assertEqual((first.license, first.data, again.data), ("mitre-attack-terms-of-use", {"v": 1}, {"v": 1}))
        self.assertEqual(first.sha256, again.sha256)
        self.assertEqual(len(calls), 1)
        self.assertEqual(first.source()["urls"][0], "https://attack.mitre.org/")

    def test_unlisted_publisher_is_refused_before_download(self):
        with self.assertRaisesRegex(ValueError, "allowlist"):
            load_catalog(self.PINNED, get=lambda url: self.fail("downloaded"), policy=LicensePolicy({}), cache_dir=None)


class FakeHub:
    def __init__(self, existing=None):
        self.files: dict[str, str] = {}
        self.existing = existing or {}

    def whoami(self):
        return {"name": "tester"}

    def repo_exists(self, repo_id, repo_type="dataset"):
        return False

    def create_repo(self, repo_id, *, repo_type, private, exist_ok):
        self.repo_id = repo_id

    def update_repo_settings(self, repo_id, *, private, repo_type):
        pass

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        self.files[path_in_repo] = Path(path_or_fileobj).read_text(encoding="utf-8")

    def list_repo_files(self, repo_id, repo_type="dataset"):
        return [*self.existing, *self.files]


class FamilyPublishTests(unittest.TestCase):
    def test_layout_for_family_and_single_domains(self):
        hub = FakeHub()
        self.assertEqual(resolve_hub_layout("cyber_attack", repo="", api=hub), HubLayout("tester/halo-synth-cyber", "attack"))
        self.assertEqual(resolve_hub_layout("physics", repo="", api=hub), HubLayout("tester/halo-synth-physics", None))
        layout = HubLayout("r", "cve")
        self.assertEqual((layout.train, layout.sidecar, layout.meta, layout.export("prompts.jsonl")),
                         ("cve/train.jsonl", "cve/sidecar.jsonl", "cve/meta.json", "cve/prompts.jsonl"))
        self.assertEqual((HubLayout("r").train, HubLayout("r").sidecar), ("data/train.jsonl", "sidecar.jsonl"))

    def test_subset_publish_keeps_other_subsets_in_the_card(self):
        other = {"subset": "cve", "domain": "cyber_cve", "rows": 6, "licenses": ["us-gov-public-domain"],
                 "configs": [{"name": "prompts", "hub_path": "cve/prompts.jsonl", "rows": 6}], "teachers": ["t"], "source_note": "NVD"}
        with tempfile.TemporaryDirectory() as tmp:
            meta_file = Path(tmp) / "remote_meta.json"
            meta_file.write_text(json.dumps(other), encoding="utf-8")
            out = Path(tmp) / "cyber_attack"
            out.mkdir()
            train, side = out / "train.jsonl", out / "sidecar.jsonl"
            train.write_text(json.dumps({"id": "a1", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "x\nFinal: A"}]}) + "\n", encoding="utf-8")
            side.write_text(json.dumps({"id": "a1", "mode": "template", "kept": True, "question": "q", "gold": label_gold("A"),
                                        "assistant": "x\nFinal: A", "check": {"ok": True, "method": "final_answer"},
                                        "source": {"license": "mitre-attack-terms-of-use"}}) + "\n", encoding="utf-8")
            hub = FakeHub(existing=["cve/meta.json", "cve/train.jsonl", "README.md"])
            with patch("posttrain.synth.publish.validate_template_release", side_effect=lambda d, t, s: s):
                got = publish_domain(
                    domain="cyber_attack", mode="template", train_path=train, sidecar_path=side,
                    settings=load_config().publish, teachers=["t"], source_note="ATT&CK", n_kept=1,
                    token="hf_test", api=hub, download=lambda repo, path: meta_file if path == "cve/meta.json" else None,
                )
        self.assertEqual((got["repo_id"], got["subset"]), ("tester/halo-synth-cyber", "attack"))
        self.assertIn("attack/train.jsonl", hub.files)
        self.assertIn("attack/sidecar.jsonl", hub.files)
        self.assertFalse(any(p.startswith("data/") or p == "sidecar.jsonl" for p in hub.files))
        self.assertEqual(json.loads(hub.files["attack/meta.json"])["licenses"], ["mitre-attack-terms-of-use"])
        card = hub.files["README.md"]
        self.assertIn("- config_name: default\n  data_files:\n  - split: train\n    path:\n    - attack/train.jsonl\n    - cve/train.jsonl\n", card)
        self.assertNotIn("*", card.split("---")[1])
        for config in ("config_name: cve\n", "config_name: cve_prompts",
                       "config_name: attack\n", "path: attack/train.jsonl"):
            self.assertIn(config, card)
        self.assertIn("license: other", card)
        self.assertIn("The MITRE Corporation", hub.files["LICENSE"])
        self.assertIn("us-gov-public-domain", hub.files["LICENSE"])

    def test_eval_rides_beside_train_and_stays_out_of_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cyber_attack"
            out.mkdir()
            train, side, held = out / "train.jsonl", out / "sidecar.jsonl", out / "eval.jsonl"
            train.write_text(json.dumps({"id": "a1", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "x\nFinal: A"}]}) + "\n", encoding="utf-8")
            side.write_text(json.dumps({"id": "a1", "mode": "template", "kept": True, "question": "q", "gold": label_gold("A"),
                                        "assistant": "x\nFinal: A", "check": {"ok": True, "method": "final_answer"},
                                        "source": {"license": "mitre-attack-terms-of-use"}}) + "\n", encoding="utf-8")
            held.write_text(json.dumps({"id": "e1", "messages": [{"role": "user", "content": "held q"}], "gold": "B",
                                        "train_policy": "never", "split": "test"}) + "\n", encoding="utf-8")
            hub = FakeHub()
            with patch("posttrain.synth.publish.validate_template_release", side_effect=lambda d, t, s: s):
                got = publish_domain(
                    domain="cyber_attack", mode="template", train_path=train, sidecar_path=side,
                    settings=load_config().publish, teachers=["t"], source_note="ATT&CK", n_kept=1,
                    token="hf_test", api=hub, download=lambda repo, path: None, eval_path=held,
                )
        self.assertEqual(got["eval_rows"], 1)
        self.assertEqual(json.loads(hub.files["attack/eval.jsonl"])["id"], "e1")
        self.assertEqual(json.loads(hub.files["attack/meta.json"])["eval_rows"], 1)
        self.assertEqual([p for p, text in hub.files.items() if "held q" in text], ["attack/eval.jsonl"])
        configs = {c["config_name"]: c for c in yaml.safe_load(hub.files["README.md"].split("---")[1])["configs"]}
        self.assertEqual(configs["default"]["data_files"][0]["path"], ["attack/train.jsonl"])
        self.assertEqual(configs["attack_eval"]["data_files"], [{"split": "test", "path": "attack/eval.jsonl"}])

    def test_eval_merge_refuses_trainable_or_training_prompts(self):
        train = [{"id": "t", "messages": [{"role": "user", "content": "shared"}]}]
        held = {"id": "e", "messages": [{"role": "user", "content": "held"}], "train_policy": "never"}
        merged, stats = merge_eval_rows([held], [held, {**held, "id": "e2", "messages": [{"role": "user", "content": "new"}]}], train)
        self.assertEqual([r["id"] for r in merged], ["e", "e2"])
        self.assertEqual(stats, {"kept_existing": 1, "appended": 1, "skipped_dupes": 1})
        with self.assertRaisesRegex(ValueError, "train_policy"):
            merge_eval_rows([], [{**held, "train_policy": "train"}], train)
        with self.assertRaisesRegex(ValueError, "also training prompts"):
            merge_eval_rows([], [{**held, "messages": [{"role": "user", "content": "shared"}]}], train)

    def test_notice_only_for_licences_that_require_one(self):
        self.assertNotIn("Required notices", build_license_notice(["us-gov-public-domain"]))


class WiringTests(unittest.TestCase):
    def test_taxonomy_topics_match_builders_and_catalog_keys(self):
        self.assertEqual(tuple(domain_spec("cyber_attack")["topics"]), ATTACK_TASKS)
        self.assertEqual(tuple(domain_spec("cyber_controls")["topics"]), CONTROL_TASKS)
        named = {spec["catalog"] for spec in load_taxonomy()["domains"].values() if isinstance(spec, dict) and spec.get("catalog")}
        self.assertEqual(named, set(CATALOG_SOURCES))
        for _pinned, _build, tasks in CATALOG_SOURCES.values():
            self.assertTrue(tasks)

    def test_every_cyber_subset_is_in_one_family(self):
        subsets = {spec["hub_subset"] for name, spec in load_taxonomy()["domains"].items() if name.startswith("cyber_")}
        self.assertEqual(subsets, {"cve", "attack", "controls", "assessment", "advisory"})

    def test_cli_parses_the_catalog_subcommand(self):
        args = build_parser().parse_args(["catalog", "--domain", "cyber_controls", "--tasks", "family_choice", "--no-publish"])
        self.assertEqual((args.mode, args.domain, args.tasks), ("catalog", "cyber_controls", "family_choice"))


if __name__ == "__main__":
    unittest.main()
