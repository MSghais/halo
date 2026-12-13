"""Domain packages: taxonomy fragments, aliases, declared decontam evals and seed commands."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrain.synth import meta
from posttrain.synth.decontam import DOMAIN_BENCHMARKS, required_benchmarks
from posttrain.synth.domains import seed_commands
from posttrain.synth.generate import build_parser
from posttrain.synth.meta import domain_spec, load_taxonomy, resolve_template_source


class FragmentTests(unittest.TestCase):
    def _load(self, base: str, fragments: dict[str, str]) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "taxonomy.yaml").write_text(base, encoding="utf-8")
            for name, text in fragments.items():
                (root / "domains" / name).mkdir(parents=True)
                (root / "domains" / name / "taxonomy.yaml").write_text(text, encoding="utf-8")
            with patch.object(meta, "TAXONOMY_PATH", root / "taxonomy.yaml"), patch.object(meta, "DOMAINS_DIR", root / "domains"), \
                    patch.object(meta, "_TAXONOMY", None):
                return meta.load_taxonomy(root / "taxonomy.yaml")

    def test_fragments_add_domains_and_aliases(self):
        tax = self._load("domains:\n  physics: {mode: template}\n", {"sec": "aliases: {security: sec_x}\ndomains:\n  sec_x: {mode: template}\n"})
        self.assertEqual(set(tax["domains"]), {"physics", "sec_x"})
        self.assertEqual(tax["aliases"], {"security": "sec_x"})

    def test_a_fragment_cannot_redefine_a_domain(self):
        with self.assertRaisesRegex(ValueError, "physics"):
            self._load("domains:\n  physics: {mode: template}\n", {"dup": "domains:\n  physics: {mode: grounded}\n"})


class CyberPackTests(unittest.TestCase):
    def test_cyber_lives_only_in_its_fragment(self):
        base = Path(meta.TAXONOMY_PATH).read_text(encoding="utf-8")
        self.assertNotIn("cyber", base)
        self.assertEqual({k for k in load_taxonomy()["domains"] if k.startswith("cyber")},
                         {"cyber", "cyber_cve", "cyber_attack", "cyber_controls", "cyber_assessment", "cyber_advisory"})
        self.assertEqual(resolve_template_source("cybersecurity"), resolve_template_source("cyber"))

    def test_declared_evals_feed_decontamination(self):
        self.assertNotIn("cyber_cve", DOMAIN_BENCHMARKS)
        expected = (
            "cti_mcq", "cti_rcm", "secqa_v1", "secqa_v2",
            "mmlu_computer_security", "wmdp_cyber", "cybermetric_2000",
        )
        for name in ("cyber", "cyber_cve", "cyber_attack", "cyber_controls", "cyber_advisory", "cyber_assessment"):
            self.assertEqual(required_benchmarks(name), expected)
        self.assertEqual(required_benchmarks("physics"), DOMAIN_BENCHMARKS["physics"])
        self.assertIsNone(required_benchmarks("insurance"))

    def test_heimdall_excludes_the_seven_public_cyber_evals(self):
        from posttrain.datasets.catalog_lib import load_catalog

        entry = next(row for row in load_catalog()["entries"] if row["id"] == "cyber_heimdall")
        overlap = entry["train"]["convert"]["exclude_overlap"]
        keys = {(row["hf_path"], row.get("subset"), row["split"]) for row in overlap}
        self.assertEqual(keys, {
            ("AI4Sec/cti-bench", "cti-mcq", "test"),
            ("AI4Sec/cti-bench", "cti-rcm", "test"),
            ("tihanyin/CyberMetric", "CyberMetric-2000-v1.json", "test"),
            ("zefang-liu/secqa", "secqa_v1", "test"),
            ("zefang-liu/secqa", "secqa_v2", "test"),
            ("cais/mmlu", "computer_security", "test"),
            ("cais/wmdp", "wmdp-cyber", "test"),
        })

    def test_every_seed_command_is_a_subcommand(self):
        commands = seed_commands()
        self.assertEqual(set(commands), {"cve", "catalog", "assessment", "advisory"})
        parser = build_parser()
        for name, command in commands.items():
            args = parser.parse_args([name, "--domain", "cyber_cve", *(["--start", "2025-01-01"] if name == "cve" else [])])
            self.assertEqual(args.mode, name)
            self.assertIs(commands[args.mode].fetch_seeds, command.fetch_seeds)


if __name__ == "__main__":
    unittest.main()
