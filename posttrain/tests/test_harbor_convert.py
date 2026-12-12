"""Harbor / preference / score-slice convert paths (no Hub calls)."""

from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from posttrain.datasets import convert as convert_mod
from posttrain.datasets.harbor import (
    read_harbor_instruction,
    read_harbor_solution,
    row_excluded_from_train,
)


def _tar_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, payload in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _open_tar(files: dict[str, bytes]) -> tarfile.TarFile:
    return tarfile.open(fileobj=io.BytesIO(_tar_bytes(files)))


class HarborReadersTest(unittest.TestCase):
    def test_instruction_ignores_symlink_named_instruction(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as archive:
            payload = b"Fix the bounds check.\n"
            info = tarfile.TarInfo("task/instruction.md")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
            secret = b"not the question"
            hidden = tarfile.TarInfo("task/solution/fix.patch")
            hidden.size = len(secret)
            archive.addfile(hidden, io.BytesIO(secret))
            link = tarfile.TarInfo("task/solution/instruction.md")
            link.type = tarfile.SYMTYPE
            link.linkname = "task/solution/fix.patch"
            archive.addfile(link)
        buf.seek(0)
        with tarfile.open(fileobj=buf) as archive:
            self.assertEqual(read_harbor_instruction(archive), "Fix the bounds check.")
            self.assertEqual(read_harbor_solution(archive), "not the question")

    def test_solution_prefers_solve_sh(self):
        with _open_tar(
            {
                "task/instruction.md": b"Q\n",
                "task/solution/solve.sh": b"echo ok\n",
                "task/solution/extra.patch": b"diff\n",
            }
        ) as archive:
            self.assertEqual(read_harbor_solution(archive), "echo ok")

    def test_solution_skips_ambiguous_and_symlinks(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as archive:
            for name, payload in (
                ("task/instruction.md", b"Q\n"),
                ("task/solution/a.patch", b"a\n"),
                ("task/solution/b.patch", b"b\n"),
            ):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        buf.seek(0)
        with tarfile.open(fileobj=buf) as archive:
            self.assertIsNone(read_harbor_solution(archive))

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as archive:
            payload = b"secret\n"
            real = tarfile.TarInfo("task/solution/real.patch")
            real.size = len(payload)
            archive.addfile(real, io.BytesIO(payload))
            link = tarfile.TarInfo("task/solution/solve.sh")
            link.type = tarfile.SYMTYPE
            link.linkname = "task/solution/real.patch"
            archive.addfile(link)
        buf.seek(0)
        with tarfile.open(fileobj=buf) as archive:
            # Symlink solve.sh ignored; only one regular patch remains.
            self.assertEqual(read_harbor_solution(archive), "secret")


class HarborFilterTest(unittest.TestCase):
    def test_excludes_quarantine_holdouts_and_vuln_reproduction(self):
        self.assertTrue(row_excluded_from_train({"usage": "quarantine_only"}))
        self.assertTrue(row_excluded_from_train({"pool": "dev_panel_100"}))
        self.assertTrue(row_excluded_from_train({"training_admissible": False}))
        self.assertTrue(row_excluded_from_train({"split": "validation"}))
        self.assertTrue(row_excluded_from_train({"pool": "vuln_reproduction_triage"}))
        self.assertFalse(
            row_excluded_from_train(
                {"training_admissible": True, "pool": "defensive_repo_patch", "split": "train"}
            )
        )


class HarborConvertTest(unittest.TestCase):
    def test_default_seeds_exclude_solution_and_holdouts(self):
        rows = [
            {
                "task_id": "held",
                "instruction": "held out",
                "usage": "held_out_eval",
                "training_admissible": False,
                "pool": "dev_panel_100",
            },
            {
                "task_id": "quarantine",
                "instruction": "quarantine",
                "usage": "quarantine_only",
            },
            {
                "task_id": "vuln",
                "instruction": "crash me",
                "pool": "vuln_reproduction_triage",
                "training_admissible": True,
            },
            {
                "task_id": "ok-1",
                "instruction": "Repair the check.",
                "pool": "defensive_repo_patch",
                "training_admissible": True,
                "split": "train",
                "source_license": "Apache-2.0",
            },
        ]
        entry = {
            "id": "ultraterminal_hard",
            "license": "other",
            "train": {
                "hf_path": "harness-hub/UltraTerminal",
                "revision": "pin",
                "split": "hard",
                "format": "harbor",
                "convert": {
                    "kind": "harbor",
                    "question_field": "instruction",
                    "row_license_field": "source_license",
                },
            },
        }

        def fake_stream(*_a, **_k):
            return rows

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = convert_mod.convert_harbor(
                entry,
                n=10,
                out_dir=out,
                with_solution=False,
                stream_rows_fn=fake_stream,
            )
            seeds = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(seeds), 1)
            self.assertEqual(seeds[0]["question"], "Repair the check.")
            self.assertEqual(seeds[0]["gold"], "")
            self.assertNotIn("solution", json.dumps(seeds[0]))
            self.assertFalse((out / "ultraterminal_hard.solution.messages.jsonl").exists())

    def test_with_solution_writes_separate_file(self):
        rows = [
            {
                "task_id": "ok-1",
                "instruction": "Repair the check.",
                "pool": "defensive_repo_patch",
                "training_admissible": True,
                "source_license": "MIT",
            }
        ]
        entry = {
            "id": "ultraterminal_hard",
            "license": "other",
            "train": {
                "hf_path": "harness-hub/UltraTerminal",
                "revision": "pin",
                "split": "hard",
                "format": "harbor",
                "convert": {
                    "kind": "harbor",
                    "question_field": "instruction",
                    "row_license_field": "source_license",
                },
            },
        }

        def fake_stream(*_a, **_k):
            return rows

        def sol_reader(task_id: str) -> str | None:
            return "patch body" if task_id == "ok-1" else None

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            convert_mod.convert_harbor(
                entry,
                n=10,
                out_dir=out,
                with_solution=True,
                stream_rows_fn=fake_stream,
                solution_reader=sol_reader,
            )
            sol_path = out / "ultraterminal_hard.solution.messages.jsonl"
            self.assertTrue(sol_path.is_file())
            row = json.loads(sol_path.read_text().splitlines()[0])
            self.assertEqual(row["messages"][0]["content"], "Repair the check.")
            self.assertEqual(row["messages"][1]["content"], "patch body")

    def test_bundle_question_from_skips_missing_archive(self):
        rows = [
            {
                "task_id": "missing",
                "training_admissible": True,
                "pool": "defensive_repo_patch",
                "split": "train",
            },
            {
                "task_id": "patch-1",
                "training_admissible": True,
                "pool": "defensive_repo_patch",
                "split": "train",
            },
        ]
        entry = {
            "id": "ultracyber",
            "license": "mit",
            "train": {
                "hf_path": "harness-hub/UltraCyber",
                "revision": "pin",
                "split": "train",
                "format": "harbor",
                "convert": {"kind": "harbor", "question_from": "harbor_bundle"},
            },
        }

        def fake_stream(*_a, **_k):
            return rows

        def instr(task_id: str) -> str | None:
            return "Repair the check." if task_id == "patch-1" else None

        with tempfile.TemporaryDirectory() as tmp:
            path = convert_mod.convert_harbor(
                entry,
                n=10,
                out_dir=Path(tmp),
                stream_rows_fn=fake_stream,
                instruction_reader=instr,
            )
            seeds = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(seeds), 1)
            self.assertEqual(seeds[0]["task_id"], "patch-1")


class PreferenceConvertTest(unittest.TestCase):
    def test_requires_checker(self):
        entry = {
            "id": "cyber_vuln_dpo",
            "license": "apache-2.0",
            "train": {
                "hf_path": "CyberNative/Code_Vulnerability_Security_DPO",
                "revision": "pin",
                "split": "train",
                "format": "preference_pairs",
                "convert": {
                    "kind": "preference_pairs",
                    "prompt": "question",
                    "chosen": "chosen",
                    "rejected": "rejected",
                    "system": "system",
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "--checker"):
                convert_mod.convert_preference_pairs(
                    entry, n=1, out_dir=Path(tmp), checker=None, stream_rows_fn=lambda *a, **k: []
                )

    def test_checker_reject_and_keep(self):
        rows = [
            {
                "question": "q1",
                "chosen": "safe",
                "rejected": "vuln",
                "system": "sys",
            },
            {
                "question": "q2",
                "chosen": "bad",
                "rejected": "also-bad",
                "system": "",
            },
            {
                "question": "q3",
                "chosen": "same",
                "rejected": "same",
            },
        ]
        entry = {
            "id": "cyber_vuln_dpo",
            "license": "apache-2.0",
            "train": {
                "hf_path": "CyberNative/Code_Vulnerability_Security_DPO",
                "revision": "pin",
                "split": "train",
                "format": "preference_pairs",
                "convert": {
                    "kind": "preference_pairs",
                    "prompt": "question",
                    "chosen": "chosen",
                    "rejected": "rejected",
                    "system": "system",
                },
            },
        }
        checker = f"{sys.executable} -c \"import json,sys; p=json.load(sys.stdin); sys.exit(0 if p['chosen']=='safe' else 1)\""

        def fake_stream(*_a, **_k):
            return rows

        with tempfile.TemporaryDirectory() as tmp:
            path = convert_mod.convert_preference_pairs(
                entry,
                n=10,
                out_dir=Path(tmp),
                checker=checker,
                stream_rows_fn=fake_stream,
            )
            kept = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["prompt"][-1]["content"], "q1")
            self.assertEqual(kept[0]["chosen"][0]["content"], "safe")
            self.assertEqual(kept[0]["rejected"][0]["content"], "vuln")


class ScoreSliceConvertTest(unittest.TestCase):
    def test_refuses_full_dump_and_filters_score(self):
        entry = {
            "id": "code_opencodeinstruct",
            "license": "cc-by-4.0",
            "train": {
                "hf_path": "nvidia/OpenCodeInstruct",
                "revision": "pin",
                "split": "train",
                "format": "columns",
                "convert": {
                    "kind": "score_slice",
                    "user": "input",
                    "assistant": "output",
                    "score_field": "average_test_score",
                    "min_score": 1.0,
                },
            },
        }
        rows = [
            {"input": "a", "output": "A", "average_test_score": "0.5"},
            {"input": "b", "output": "B", "average_test_score": "1.0"},
            {"input": "c", "output": "C", "average_test_score": "1"},
        ]

        def fake_stream(*_a, **_k):
            return rows

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaisesRegex(ValueError, "refuse full dump"):
                convert_mod.convert_score_slice(
                    entry, n=None, out_dir=out, stream_rows_fn=fake_stream
                )
            path = convert_mod.convert_score_slice(
                entry, n=10, out_dir=out, stream_rows_fn=fake_stream
            )
            kept = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(kept), 2)
            self.assertEqual(kept[0]["messages"][0]["content"], "b")


class ReviewRequiredTest(unittest.TestCase):
    def test_convert_entry_refuses_review_required(self):
        catalog = {
            "entries": [
                {
                    "id": "cyber_trendyol",
                    "license": "apache-2.0",
                    "train": {
                        "hf_path": "Trendyol/x",
                        "format": "messages",
                        "train_policy": "review_required",
                    },
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            orig = convert_mod.load_catalog
            convert_mod.load_catalog = lambda: catalog  # type: ignore[assignment]
            try:
                with self.assertRaisesRegex(ValueError, "review_required"):
                    convert_mod.convert_entry("cyber_trendyol", n=1, out_dir=out)
            finally:
                convert_mod.load_catalog = orig  # type: ignore[assignment]


if __name__ == "__main__":
    unittest.main()
