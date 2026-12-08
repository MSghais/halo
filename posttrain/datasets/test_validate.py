#!/usr/bin/env python3
"""Fixture-backed tests for validate.py / catalog_lib (stdlib unittest).

Requires datasets/fixtures/*.parquet from capture_fixtures.py (real Hub rows).

    uv sync --group local
    uv run --group local python datasets/capture_fixtures.py
    uv run --group local python datasets/test_validate.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import yaml

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import catalog_lib  # noqa: E402
import convert  # noqa: E402
import validate  # noqa: E402

_BENCHMARKS_PATH = _ROOT / "hub" / "benchmarks.yaml"


class ConvertSpec(unittest.TestCase):
    def test_sharegpt_roles_and_system_column(self) -> None:
        run = convert.converter_from_spec(
            {"kind": "messages", "column": "c", "role_key": "from", "content_key": "value", "system_column": "s"}
        )
        out = run({"s": "sys", "c": [{"from": "human", "value": " q "}, {"from": "gpt", "value": "a"}]})
        self.assertEqual(
            [(m["role"], m["content"]) for m in out["messages"]],
            [("system", "sys"), ("user", "q"), ("assistant", "a")],
        )

    def test_unusable_rows_are_dropped_whole(self) -> None:
        run = convert.converter_from_spec(
            {"kind": "columns", "user": "u", "assistant": "a", "max_total_chars": 10}
        )
        self.assertEqual(run({"u": "q", "a": ""})["messages"], [])
        self.assertEqual(run({"u": "q", "a": "x" * 10})["messages"], [])
        self.assertEqual(len(run({"u": "q", "a": "x" * 9})["messages"]), 2)

    def test_unknown_kind_raises(self) -> None:
        with self.assertRaises(ValueError):
            convert.converter_from_spec({"kind": "nope"})


class CatalogRatioSemantics(unittest.TestCase):
    def test_no_legacy_weight_keys(self) -> None:
        catalog = catalog_lib.load_catalog()
        for name, dom in (catalog.get("domains") or {}).items():
            for src in dom.get("train_sources") or []:
                self.assertNotIn(
                    "weight",
                    src,
                    msg=f"{name} still has weight=; rename to mix_weight_intent",
                )
                self.assertNotIn("dataset_ratio", src)

    def test_show_halo_dataset_is_refs_only(self) -> None:
        catalog = catalog_lib.load_catalog()
        refs = catalog_lib.resolve_domain_halo_dataset(catalog, "general")
        self.assertTrue(refs)
        for ref in refs:
            self.assertIsInstance(ref, str)
            self.assertNotIn("dataset_ratio", ref)
            self.assertNotIn("mix_weight_intent", ref)

    def test_eval_benchmarks_resolve_in_hub_benchmarks(self) -> None:
        """Every catalog eval_benchmarks ref's benchmark: ids must exist in hub/benchmarks.yaml."""
        catalog = catalog_lib.load_catalog()
        bench_doc = yaml.safe_load(_BENCHMARKS_PATH.read_text(encoding="utf-8")) or {}
        benchmarks = bench_doc.get("benchmarks") or {}
        by_id = {e["id"]: e for e in catalog.get("entries") or [] if e.get("id")}

        for domain, dom in (catalog.get("domains") or {}).items():
            for row in dom.get("eval_benchmarks") or []:
                ref = row.get("ref")
                self.assertIsNotNone(ref, msg=f"{domain}: eval_benchmarks row missing ref")
                ent = by_id.get(ref)
                self.assertIsNotNone(
                    ent,
                    msg=f"{domain}: eval_benchmarks ref {ref!r} not in catalog entries",
                )
                assert ent is not None
                for item in ent.get("eval") or []:
                    bid = item.get("benchmark")
                    if not bid:
                        continue
                    self.assertIn(
                        bid,
                        benchmarks,
                        msg=(
                            f"{domain}/{ref}: benchmark {bid!r} missing from "
                            f"hub/benchmarks.yaml"
                        ),
                    )
                    spec = benchmarks[bid]
                    # task defaults to the key when omitted; null requires an explicit reason.
                    if "task" in spec and spec["task"] is None:
                        self.assertTrue(
                            (spec.get("reason") or "").strip(),
                            msg=(
                                f"hub/benchmarks.yaml[{bid!r}] has task: null "
                                f"but no reason"
                            ),
                        )


class FixtureValidate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        missing = [
            eid
            for eid in ("chat_ultrachat", "instruct_tulu3", "math_openr1", "math_gsm8k_train")
            if not validate.fixture_path(eid).is_file()
        ]
        if missing:
            raise unittest.SkipTest(
                f"missing fixtures {missing}; run datasets/capture_fixtures.py first"
            )

    def test_ultrachat_row_shape(self) -> None:
        rows = validate.load_fixture_rows("chat_ultrachat")
        self.assertGreaterEqual(len(rows), 1)
        self.assertIn("messages", rows[0])
        errs = validate.check_row_shape(rows[0]["messages"], col="messages")
        self.assertEqual(errs, [])

    def test_validate_entry_fixtures_only(self) -> None:
        rc = validate.main(
            [
                "--entry",
                "chat_ultrachat",
                "--method",
                "sft",
                "--fixtures-only",
                "--skip-length",
                "--skip-overlap",
                "-n",
                "20",
            ]
        )
        self.assertEqual(rc, 0)

    def test_convert_alpaca_shape(self) -> None:
        import convert

        row = {
            "instruction": "Say hi",
            "input": "",
            "output": "Hello",
        }
        msg = convert.alpaca_to_messages(row)
        errs = validate.check_row_shape(msg["messages"], col="messages")
        self.assertEqual(errs, [])


if __name__ == "__main__":
    raise SystemExit(unittest.main())
