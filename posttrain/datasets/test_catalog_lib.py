"""Tests for catalogs/ merge load in catalog_lib."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import catalog_lib


class CatalogMergeTests(unittest.TestCase):
    def test_default_catalog_loads_packs(self):
        catalog = catalog_lib.load_catalog()
        self.assertEqual(catalog.get("version"), 1)
        self.assertTrue(catalog.get("standalone"))
        self.assertNotIn("includes", catalog)
        entries = catalog.get("entries") or []
        domains = catalog.get("domains") or {}
        self.assertGreaterEqual(len(entries), 100)
        self.assertIn("cyber", domains)
        self.assertIn("science", domains)
        self.assertIn("document_intake", domains)
        ids = [e["id"] for e in entries]
        self.assertEqual(len(ids), len(set(ids)))
        by_id = {e["id"]: e for e in entries}
        # science mix cross-refs entries that live in other packs
        for src in domains["science"].get("train_sources") or []:
            ref = src.get("ref")
            if ref:
                self.assertIn(ref, by_id)

    def test_single_file_without_includes_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.yaml"
            path.write_text(
                "version: 1\nentries:\n  - id: a\n    domain: general\ndomains:\n  general:\n    sector: general\n",
                encoding="utf-8",
            )
            data = catalog_lib.load_catalog(path)
            self.assertEqual(data["entries"][0]["id"], "a")
            self.assertIn("general", data["domains"])

    def test_duplicate_entry_id_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "catalog.yaml").write_text(
                "version: 1\nstandalone: true\nincludes:\n  - a\n  - b\n",
                encoding="utf-8",
            )
            for name in ("a", "b"):
                pack = root / name
                pack.mkdir()
                (pack / "domain.yaml").write_text(f"sector: {name}\n", encoding="utf-8")
                (pack / "entries.yaml").write_text(
                    "entries:\n  - id: shared\n    domain: " + name + "\n",
                    encoding="utf-8",
                )
            with self.assertRaises(ValueError) as ctx:
                catalog_lib.load_catalog(root / "catalog.yaml")
            self.assertIn("duplicate entry id", str(ctx.exception))

    def test_missing_domain_yaml_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "catalog.yaml").write_text(
                "version: 1\nincludes:\n  - cyber\n",
                encoding="utf-8",
            )
            (root / "cyber").mkdir()
            (root / "cyber" / "entries.yaml").write_text("entries: []\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                catalog_lib.load_catalog(root / "catalog.yaml")


if __name__ == "__main__":
    unittest.main()
