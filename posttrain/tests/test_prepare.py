"""Prepare converts non-halo_ready domains, drops eval overlap, and publishes Hub datasets."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

POSTTRAIN = Path(__file__).resolve().parents[1]
DATASETS = POSTTRAIN / "datasets"
sys.path.insert(0, str(DATASETS))
sys.path.insert(0, str(POSTTRAIN.parent))

import prepare  # noqa: E402
from catalog_lib import load_catalog, write_ready_sidecar  # noqa: E402


def _chat(user: str, assistant: str = "A. Answer") -> dict:
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


class FakeHub:
    def __init__(self, name: str = "tester") -> None:
        self.name = name
        self.repos: list[tuple[str, bool]] = []
        self.uploads: list[dict] = []
        self.visibility: list[tuple[str, bool]] = []

    def whoami(self) -> dict:
        return {"name": self.name}

    def create_repo(self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool) -> None:
        self.repos.append((repo_id, private))

    def update_repo_settings(self, repo_id: str, *, private: bool, repo_type: str = "dataset") -> None:
        self.visibility.append((repo_id, private))

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message) -> None:
        self.uploads.append(
            {
                "path": str(path_or_fileobj),
                "path_in_repo": path_in_repo,
                "repo_id": repo_id,
                "commit_message": commit_message,
            }
        )


class PrepareUnit(unittest.TestCase):
    def test_medicine_selects_three_train_entries(self) -> None:
        catalog = load_catalog()
        entries = prepare.domain_prepare_entries(catalog, "medicine")
        self.assertEqual(
            [e["id"] for e in entries],
            ["med_medmcqa", "med_medqa", "med_frenchmedmcqa"],
        )
        for ent in entries:
            prepare.require_publishable_license(ent["id"], ent.get("license"))
            prepare.require_converter(ent)

    def test_missing_converter_names_entry(self) -> None:
        entry = {
            "id": "phys_webinstruct",
            "license": "apache-2.0",
            "train": {"hf_path": "TIGER-Lab/WebInstruct-verified", "format": "question_answer"},
        }
        with self.assertRaises(ValueError) as ctx:
            prepare.require_converter(entry)
        self.assertIn("phys_webinstruct", str(ctx.exception))

    def test_noncommercial_license_refused(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            prepare.require_publishable_license("phys_megascience", "cc-by-nc-sa-4.0")
        self.assertIn("non-commercial", str(ctx.exception))

    def test_missing_license_refused(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            prepare.require_publishable_license("instruct_alpaca", None)
        self.assertIn("missing license", str(ctx.exception))

    def test_drop_overlap_removes_matching_rows(self) -> None:
        index = prepare.contamination.BenchmarkIndex()
        question = (
            "Which antibiotic is preferred for uncomplicated cystitis in pregnancy "
            "according to current guidelines?"
        )
        self.assertTrue(index.add("medqa", 0, question))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "raw.jsonl"
            dest = root / "clean.jsonl"
            rows = [_chat(question), _chat("Unrelated anatomy question about the femur shaft?")]
            src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            stats = prepare.drop_overlap_jsonl(src, dest, index)
            self.assertEqual(stats, {"n_written": 1, "n_dropped_overlap": 1})
            kept = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()]
            self.assertIn("femur", kept[0]["messages"][0]["content"])

    def test_sidecar_reuse_skips_upload(self) -> None:
        catalog = {
            "domains": {
                "medicine": {
                    "halo_ready": False,
                    "halo_dataset": None,
                    "train_sources": [
                        {"ref": "med_medqa", "include_in_halo": False},
                    ],
                    "eval_benchmarks": [],
                }
            },
            "entries": [
                {
                    "id": "med_medqa",
                    "license": "cc-by-4.0",
                    "revision": "abc123",
                    "halo_ready": False,
                    "train": {
                        "hf_path": "GBaker/MedQA-USMLE-4-options",
                        "split": "train",
                        "format": "multiple_choice",
                        "halo_dataset": None,
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            side = Path(tmp) / "medicine.yaml"
            write_ready_sidecar(
                "medicine",
                {
                    "domain": "medicine",
                    "halo_dataset": ["tester/halo-ft-medicine-med_medqa"],
                    "sources": [
                        {
                            "entry_id": "med_medqa",
                            "repo_id": "tester/halo-ft-medicine-med_medqa",
                            "revision": "abc123",
                        }
                    ],
                },
                path=side,
            )
            with mock.patch.object(prepare, "load_ready_sidecar", return_value=json.loads(
                json.dumps(
                    {
                        "domain": "medicine",
                        "halo_dataset": ["tester/halo-ft-medicine-med_medqa"],
                        "sources": [
                            {
                                "entry_id": "med_medqa",
                                "repo_id": "tester/halo-ft-medicine-med_medqa",
                                "revision": "abc123",
                            }
                        ],
                    }
                )
            )), mock.patch.object(prepare, "ready_sidecar_path", return_value=side):
                api = FakeHub()
                convert = mock.Mock()
                result = prepare.prepare_domain(
                    "medicine",
                    catalog=catalog,
                    api=api,
                    convert_entry=convert,
                    stream_rows=lambda *a, **k: [],
                    owner="tester",
                )
            self.assertEqual(result["status"], "reused")
            convert.assert_not_called()
            self.assertEqual(api.uploads, [])

    def test_prepare_falls_back_to_local_jsonl_without_token(self) -> None:
        catalog = {
            "domains": {
                "medicine": {
                    "halo_ready": False,
                    "halo_dataset": None,
                    "train_sources": [{"ref": "med_medqa", "include_in_halo": False}],
                    "eval_benchmarks": [],
                }
            },
            "entries": [
                {
                    "id": "med_medqa",
                    "license": "cc-by-4.0",
                    "revision": "rev1",
                    "halo_ready": False,
                    "train": {
                        "hf_path": "GBaker/MedQA-USMLE-4-options",
                        "split": "train",
                        "format": "multiple_choice",
                        "halo_dataset": None,
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            raw = out_dir / "med_medqa.messages.jsonl"
            raw.write_text(json.dumps(_chat("Train-only clinical question about lipids?")) + "\n", encoding="utf-8")
            side_path = Path(tmp) / "ready" / "medicine.yaml"

            def fake_convert(entry_id, *, n, out_dir):  # noqa: ANN001
                return raw

            with mock.patch.dict(os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}, clear=False), mock.patch.object(
                prepare, "load_ready_sidecar", return_value=None
            ), mock.patch.object(
                prepare,
                "write_ready_sidecar",
                side_effect=lambda domain_id, payload, path=None: (
                    side_path.parent.mkdir(parents=True, exist_ok=True),
                    side_path.write_text(json.dumps(payload), encoding="utf-8"),
                    side_path,
                )[-1],
            ), mock.patch.object(prepare, "checkout_relative_jsonl", return_value="posttrain/datasets/out/med_medqa.ready.messages.jsonl"):
                result = prepare.prepare_domain(
                    "medicine",
                    catalog=catalog,
                    out_dir=out_dir,
                    convert_entry=fake_convert,
                    stream_rows=lambda *a, **k: [],
                )
            self.assertEqual(result["status"], "prepared_local")
            self.assertEqual(
                result["halo_dataset"],
                ["posttrain/datasets/out/med_medqa.ready.messages.jsonl"],
            )
            self.assertFalse(result["published"])

    def test_prepare_publishes_converted_source(self) -> None:
        catalog = {
            "domains": {
                "medicine": {
                    "halo_ready": False,
                    "halo_dataset": None,
                    "train_sources": [{"ref": "med_medqa", "include_in_halo": False}],
                    "eval_benchmarks": [{"ref": "eval_medqa", "role": "primary"}],
                }
            },
            "entries": [
                {
                    "id": "med_medqa",
                    "license": "cc-by-4.0",
                    "revision": "rev1",
                    "halo_ready": False,
                    "train": {
                        "hf_path": "GBaker/MedQA-USMLE-4-options",
                        "split": "train",
                        "format": "multiple_choice",
                        "halo_dataset": None,
                    },
                },
                {
                    "id": "eval_medqa",
                    "train": None,
                    "eval": [
                        {
                            "benchmark": "medqa_usmle",
                            "hf_path": "GBaker/MedQA-USMLE-4-options",
                            "split": "test",
                        }
                    ],
                },
            ],
        }
        overlap_q = (
            "A 34-year-old woman at 12 weeks gestation has dysuria; which antibiotic "
            "is preferred for uncomplicated cystitis in pregnancy?"
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            raw = out_dir / "med_medqa.messages.jsonl"
            raw.write_text(
                "\n".join(
                    json.dumps(r)
                    for r in [_chat(overlap_q), _chat("Train-only clinical question about lipids?")]
                )
                + "\n",
                encoding="utf-8",
            )

            def fake_convert(entry_id, *, n, out_dir):  # noqa: ANN001
                self.assertEqual(entry_id, "med_medqa")
                return raw

            def fake_stream(hf_path, *, split, subset, n, revision=None):  # noqa: ANN001
                self.assertEqual(split, "test")
                return [{"question": overlap_q}]

            api = FakeHub()
            side_path = Path(tmp) / "ready" / "medicine.yaml"

            with mock.patch.object(prepare, "load_ready_sidecar", return_value=None), mock.patch.object(
                prepare, "write_ready_sidecar", side_effect=lambda domain_id, payload, path=None: (
                    side_path.parent.mkdir(parents=True, exist_ok=True),
                    side_path.write_text(json.dumps(payload), encoding="utf-8"),
                    side_path,
                )[-1]
            ):
                result = prepare.prepare_domain(
                    "medicine",
                    catalog=catalog,
                    out_dir=out_dir,
                    api=api,
                    convert_entry=fake_convert,
                    stream_rows=fake_stream,
                    owner="tester",
                )

            self.assertEqual(result["status"], "prepared")
            self.assertEqual(result["halo_dataset"], ["tester/halo-ft-medicine-med_medqa"])
            self.assertEqual(api.repos, [("tester/halo-ft-medicine-med_medqa", False)])
            train_uploads = [u for u in api.uploads if u["path_in_repo"] == "data/train.jsonl"]
            self.assertEqual(len(train_uploads), 1)
            clean = out_dir / "med_medqa.ready.messages.jsonl"
            kept = [json.loads(line) for line in clean.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(kept), 1)
            self.assertIn("Train-only", kept[0]["messages"][0]["content"])

    def test_local_fallback_without_token(self) -> None:
        catalog = {
            "domains": {
                "medicine": {
                    "halo_ready": False,
                    "halo_dataset": None,
                    "train_sources": [{"ref": "med_medqa", "include_in_halo": False}],
                    "eval_benchmarks": [],
                }
            },
            "entries": [
                {
                    "id": "med_medqa",
                    "license": "cc-by-4.0",
                    "revision": "rev1",
                    "halo_ready": False,
                    "train": {
                        "hf_path": "GBaker/MedQA-USMLE-4-options",
                        "split": "train",
                        "format": "multiple_choice",
                        "halo_dataset": None,
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            raw = out_dir / "med_medqa.messages.jsonl"
            raw.write_text(json.dumps(_chat("Train-only clinical question about lipids?")) + "\n", encoding="utf-8")

            def fake_convert(entry_id, *, n, out_dir):  # noqa: ANN001
                return raw

            side_path = Path(tmp) / "ready" / "medicine.yaml"
            with mock.patch.dict(os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}, clear=False), mock.patch.object(
                prepare, "load_ready_sidecar", return_value=None
            ), mock.patch.object(
                prepare,
                "write_ready_sidecar",
                side_effect=lambda domain_id, payload, path=None: (
                    side_path.parent.mkdir(parents=True, exist_ok=True),
                    side_path.write_text(json.dumps(payload), encoding="utf-8"),
                    side_path,
                )[-1],
            ), mock.patch.object(prepare, "checkout_relative_jsonl", return_value="posttrain/datasets/out/med_medqa.ready.messages.jsonl"):
                result = prepare.prepare_domain(
                    "medicine",
                    catalog=catalog,
                    out_dir=out_dir,
                    convert_entry=fake_convert,
                    stream_rows=lambda *a, **k: [],
                )
            self.assertEqual(result["status"], "prepared_local")
            self.assertEqual(
                result["halo_dataset"],
                ["posttrain/datasets/out/med_medqa.ready.messages.jsonl"],
            )
            with self.assertRaises(RuntimeError):
                prepare.prepare_domain(
                    "medicine",
                    catalog=catalog,
                    out_dir=out_dir,
                    convert_entry=fake_convert,
                    stream_rows=lambda *a, **k: [],
                    require_hub=True,
                    force=True,
                )


class ComposePrepared(unittest.TestCase):
    def test_compose_uses_sidecar_and_fails_without(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "compose_config_under_test",
            POSTTRAIN / "scripts" / "compose_config.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)

        catalog = {
            "domains": {
                "medicine": {
                    "halo_ready": False,
                    "halo_dataset": None,
                    "train_sources": [{"ref": "med_medqa", "include_in_halo": False}],
                    "eval_benchmarks": [],
                }
            },
            "entries": [{"id": "med_medqa", "train": {"halo_dataset": None}}],
        }
        with mock.patch.object(mod, "resolve_prepared_halo_dataset", return_value=None):
            with self.assertRaises(ValueError) as ctx:
                mod.compose_payload(
                    method="sft",
                    domain_id="medicine",
                    student_id="ministral3-8b-instruct",
                    teacher_id=None,
                    catalog=catalog,
                    track=mock.Mock(),
                )
        self.assertIn("prepare.py", str(ctx.exception))

        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"

        with mock.patch.object(
            mod, "resolve_prepared_halo_dataset", return_value=["tester/halo-ft-medicine-med_medqa"]
        ), mock.patch.object(
            mod,
            "load_ready_sidecar",
            return_value={
                "domain": "medicine",
                "halo_dataset": ["tester/halo-ft-medicine-med_medqa"],
                "sources": [{"entry_id": "med_medqa", "repo_id": "tester/halo-ft-medicine-med_medqa"}],
            },
        ), mock.patch.object(
            mod,
            "load_models",
            return_value={
                "students": {
                    "ministral3-8b-instruct": {
                        "model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512",
                        "tokenizer_family": "mistral",
                    }
                }
            },
        ), mock.patch.object(
            mod,
            "load_template",
            return_value={"conversation_field": "messages", "dataset": []},
        ), mock.patch.object(mod, "domain_eval_benchmarks", return_value=[]):
            cfg, _meta, stem = mod.compose_payload(
                method="sft",
                domain_id="medicine",
                student_id="ministral3-8b-instruct",
                teacher_id=None,
                catalog=catalog,
                track=track,
            )
        self.assertEqual(cfg["dataset"], ["tester/halo-ft-medicine-med_medqa"])
        self.assertIn("medicine", stem)


class ComposeDPO(unittest.TestCase):
    def _load_compose(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "compose_config_dpo_under_test",
            POSTTRAIN / "scripts" / "compose_config.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    def test_dpo_template_map_and_missing_export(self) -> None:
        mod = self._load_compose()
        self.assertEqual(mod.TEMPLATE_NAMES["dpo"], "dpo_base.yaml")
        self.assertNotEqual(mod.TEMPLATE_NAMES["dpo"], mod.TEMPLATE_NAMES["teacher-distill"])

        catalog = {
            "domains": {
                "math": {
                    "halo_ready": True,
                    "halo_dataset": ["open-r1/OpenR1-Math-220k"],
                    "train_sources": [],
                    "eval_benchmarks": [],
                }
            },
            "entries": [],
        }
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"

        with mock.patch.object(
            mod,
            "load_models",
            return_value={
                "students": {
                    "ministral3-8b-instruct": {
                        "model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512",
                        "tokenizer_family": "mistral",
                    }
                }
            },
        ):
            with self.assertRaises(ValueError) as ctx:
                mod.compose_payload(
                    method="dpo",
                    domain_id="math",
                    student_id="ministral3-8b-instruct",
                    teacher_id=None,
                    catalog=catalog,
                    track=track,
                )
        self.assertIn("synth.export", str(ctx.exception))

    def test_dpo_compose_writes_synth_path(self) -> None:
        mod = self._load_compose()
        catalog = {
            "domains": {
                "math": {
                    "halo_ready": True,
                    "halo_dataset": ["open-r1/OpenR1-Math-220k"],
                    "train_sources": [],
                    "eval_benchmarks": [],
                }
            },
            "entries": [],
        }
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"
        export_rel = "posttrain/datasets/out/synth/math/dpo.jsonl"

        with mock.patch.object(
            mod, "resolve_synth_export", return_value=export_rel
        ), mock.patch.object(
            mod,
            "load_models",
            return_value={
                "students": {
                    "ministral3-8b-instruct": {
                        "model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512",
                        "tokenizer_family": "mistral",
                    }
                }
            },
        ), mock.patch.object(mod, "domain_eval_benchmarks", return_value=[]):
            cfg, meta, stem = mod.compose_payload(
                method="dpo",
                domain_id="math",
                student_id="ministral3-8b-instruct",
                teacher_id=None,
                catalog=catalog,
                track=track,
            )
        self.assertEqual(cfg["dataset"], export_rel)
        self.assertNotIn("conversation_field", cfg)
        self.assertEqual(cfg.get("beta"), 0.1)
        self.assertTrue(cfg.get("use_peft"))
        self.assertEqual(meta["method"], "dpo")
        self.assertEqual(meta["adapter"], "lora")
        self.assertEqual(stem, "ministral3-8b-instruct__math__dpo__lora")


class ComposeOfflineGRPO(unittest.TestCase):
    def _load_compose(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "compose_config_grpo_offline_under_test",
            POSTTRAIN / "scripts" / "compose_config.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    def test_grpo_offline_template_map_and_missing_export(self) -> None:
        mod = self._load_compose()
        self.assertEqual(mod.TEMPLATE_NAMES["grpo/offline"], "grpo_offline_base.yaml")
        self.assertNotEqual(
            mod.TEMPLATE_NAMES["grpo/offline"], mod.TEMPLATE_NAMES["teacher-distill"]
        )

        catalog = {
            "domains": {
                "math": {
                    "halo_ready": True,
                    "halo_dataset": ["open-r1/OpenR1-Math-220k"],
                    "train_sources": [],
                    "eval_benchmarks": [],
                }
            },
            "entries": [],
        }
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"

        with mock.patch.object(
            mod,
            "load_models",
            return_value={
                "students": {
                    "ministral3-8b-instruct": {
                        "model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512",
                        "tokenizer_family": "mistral",
                    }
                }
            },
        ):
            with self.assertRaises(ValueError) as ctx:
                mod.compose_payload(
                    method="grpo/offline",
                    domain_id="math",
                    student_id="ministral3-8b-instruct",
                    teacher_id=None,
                    catalog=catalog,
                    track=track,
                )
        self.assertIn("synth.export", str(ctx.exception))

    def test_grpo_offline_compose_writes_synth_path(self) -> None:
        mod = self._load_compose()
        catalog = {
            "domains": {
                "math": {
                    "halo_ready": True,
                    "halo_dataset": ["open-r1/OpenR1-Math-220k"],
                    "train_sources": [],
                    "eval_benchmarks": [],
                }
            },
            "entries": [],
        }
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"
        export_rel = "posttrain/datasets/out/synth/math/grpo_offline.jsonl"

        with mock.patch.object(
            mod, "resolve_synth_export", return_value=export_rel
        ), mock.patch.object(
            mod,
            "load_models",
            return_value={
                "students": {
                    "ministral3-8b-instruct": {
                        "model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512",
                        "tokenizer_family": "mistral",
                    }
                }
            },
        ), mock.patch.object(mod, "domain_eval_benchmarks", return_value=[]):
            cfg, meta, stem = mod.compose_payload(
                method="grpo/offline",
                domain_id="math",
                student_id="ministral3-8b-instruct",
                teacher_id=None,
                catalog=catalog,
                track=track,
            )
        self.assertEqual(cfg["dataset"], export_rel)
        self.assertNotIn("conversation_field", cfg)
        self.assertEqual(cfg.get("loss_type"), "dapo")
        self.assertTrue(cfg.get("use_peft"))
        self.assertFalse(cfg.get("remove_unused_columns", True))
        self.assertEqual(meta["method"], "grpo/offline")
        self.assertEqual(meta["adapter"], "lora")
        self.assertEqual(stem, "ministral3-8b-instruct__math__grpo-offline__lora")

    def test_resolve_synth_export_rejects_size_one_grpo_group(self) -> None:
        mod = self._load_compose()
        with tempfile.TemporaryDirectory() as tmp:
            datasets_dir = Path(tmp)
            out = datasets_dir / "out" / "synth" / "math"
            out.mkdir(parents=True)
            (out / "grpo_offline.jsonl").write_text(
                json.dumps(
                    {
                        "id": "x",
                        "prompt": [{"role": "user", "content": "1+1"}],
                        "completions": [[{"role": "assistant", "content": "2"}]],
                        "rewards": [1.0],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with mock.patch.object(mod, "DATASETS_DIR", datasets_dir):
                with self.assertRaises(ValueError) as ctx:
                    mod.resolve_synth_export("math", "grpo_offline")
            self.assertIn("need ≥2", str(ctx.exception))


class ComposeKTO(unittest.TestCase):
    def _load_compose(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "compose_config_kto_under_test",
            POSTTRAIN / "scripts" / "compose_config.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    def test_kto_weights_and_single_label_refusal(self) -> None:
        mod = self._load_compose()
        self.assertEqual(mod.TEMPLATE_NAMES["kto"], "kto_base.yaml")
        desirable, undesirable = mod.kto_label_weights(16, 1)
        self.assertEqual(desirable, 1.0)
        self.assertEqual(undesirable, 16.0)
        ratio = desirable * 16 / (undesirable * 1)
        self.assertGreaterEqual(ratio, mod.KTO_WEIGHT_RATIO_MIN)
        self.assertLessEqual(ratio, mod.KTO_WEIGHT_RATIO_MAX)

        with tempfile.TemporaryDirectory() as tmp:
            datasets_dir = Path(tmp)
            out = datasets_dir / "out" / "synth" / "code"
            out.mkdir(parents=True)
            (out / "kto.jsonl").write_text(
                json.dumps(
                    {
                        "id": "a",
                        "prompt": [{"role": "user", "content": "q"}],
                        "completion": [{"role": "assistant", "content": "a"}],
                        "label": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with mock.patch.object(mod, "DATASETS_DIR", datasets_dir):
                with self.assertRaises(ValueError) as ctx:
                    mod.resolve_synth_export("code", "kto")
            self.assertIn("single label", str(ctx.exception))

    def test_kto_compose_sets_weights_from_counts(self) -> None:
        mod = self._load_compose()
        catalog = {
            "domains": {
                "code": {
                    "halo_ready": False,
                    "halo_dataset": None,
                    "train_sources": [],
                    "eval_benchmarks": [],
                }
            },
            "entries": [],
        }
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"
        with tempfile.TemporaryDirectory() as tmp:
            datasets_dir = Path(tmp)
            out = datasets_dir / "out" / "synth" / "code"
            out.mkdir(parents=True)
            rows = []
            for i in range(16):
                rows.append(
                    json.dumps(
                        {
                            "id": f"t{i}",
                            "prompt": [{"role": "user", "content": "q"}],
                            "completion": [{"role": "assistant", "content": "ok"}],
                            "label": True,
                        }
                    )
                )
            rows.append(
                json.dumps(
                    {
                        "id": "f0",
                        "prompt": [{"role": "user", "content": "q"}],
                        "completion": [{"role": "assistant", "content": "bad"}],
                        "label": False,
                    }
                )
            )
            (out / "kto.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
            with mock.patch.object(mod, "DATASETS_DIR", datasets_dir), mock.patch.object(
                mod, "resolve_synth_export", return_value="posttrain/datasets/out/synth/code/kto.jsonl"
            ), mock.patch.object(
                mod,
                "load_models",
                return_value={
                    "students": {
                        "ministral3-8b-instruct": {
                            "model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512",
                            "tokenizer_family": "mistral",
                        }
                    }
                },
            ), mock.patch.object(mod, "domain_eval_benchmarks", return_value=[]), mock.patch.object(
                mod, "rewrite_dataset_paths", side_effect=lambda value, track: value
            ):
                cfg, meta, stem = mod.compose_payload(
                    method="kto",
                    domain_id="code",
                    student_id="ministral3-8b-instruct",
                    teacher_id=None,
                    catalog=catalog,
                    track=track,
                )
        self.assertEqual(cfg["desirable_weight"], 1.0)
        self.assertEqual(cfg["undesirable_weight"], 16.0)
        self.assertEqual(cfg["per_device_train_batch_size"], 2)
        self.assertEqual(cfg["loss_type"], "kto")
        self.assertEqual(meta["kto_labels"], {"n_true": 16, "n_false": 1})
        self.assertEqual(stem, "ministral3-8b-instruct__code__kto__lora")

    def test_kto_refuses_missing_template_on_gemma(self) -> None:
        mod = self._load_compose()
        catalog = {
            "domains": {
                "code": {
                    "halo_ready": False,
                    "halo_dataset": None,
                    "train_sources": [],
                    "eval_benchmarks": [],
                }
            },
            "entries": [],
        }
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "gemma" / "configs"
        track.name = "gemma"
        with tempfile.TemporaryDirectory() as tmp:
            datasets_dir = Path(tmp)
            out = datasets_dir / "out" / "synth" / "code"
            out.mkdir(parents=True)
            (out / "kto.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": "t",
                                "prompt": [{"role": "user", "content": "q"}],
                                "completion": [{"role": "assistant", "content": "ok"}],
                                "label": True,
                            }
                        ),
                        json.dumps(
                            {
                                "id": "f",
                                "prompt": [{"role": "user", "content": "q"}],
                                "completion": [{"role": "assistant", "content": "bad"}],
                                "label": False,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with mock.patch.object(mod, "DATASETS_DIR", datasets_dir), mock.patch.object(
                mod, "resolve_synth_export", return_value="posttrain/datasets/out/synth/code/kto.jsonl"
            ), mock.patch.object(
                mod,
                "load_models",
                return_value={
                    "students": {
                        "gemma4-e2b-it": {
                            "model_name_or_path": "google/gemma-4-E2B-it",
                            "tokenizer_family": "gemma4-e2b-it",
                        }
                    }
                },
            ), mock.patch.object(mod, "domain_eval_benchmarks", return_value=[]):
                with self.assertRaises(ValueError) as ctx:
                    mod.compose_payload(
                        method="kto",
                        domain_id="code",
                        student_id="gemma4-e2b-it",
                        teacher_id=None,
                        catalog=catalog,
                        track=track,
                    )
        self.assertIn("kto_base.yaml", str(ctx.exception))


class ComposeTeacherDistill(unittest.TestCase):
    def _load_compose(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "compose_config_distill_under_test",
            POSTTRAIN / "scripts" / "compose_config.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    def _catalog(self) -> dict:
        return {
            "domains": {
                "math": {
                    "halo_ready": True,
                    "halo_dataset": ["open-r1/OpenR1-Math-220k"],
                    "train_sources": [],
                    "eval_benchmarks": [],
                }
            },
            "entries": [],
        }

    def _models(self) -> dict:
        return {
            "students": {
                "ministral3-3b-base": {
                    "model_name_or_path": "mistralai/Ministral-3-3B-Base-2512",
                    "tokenizer_family": "ministral3-base-2512",
                }
            },
            "teachers": {
                "ministral3-8b-base": {
                    "model_name_or_path": "mistralai/Ministral-3-8B-Base-2512",
                    "tokenizer_family": "ministral3-base-2512",
                }
            },
        }

    def test_synth_distill_writes_train_jsonl_and_teacher(self) -> None:
        mod = self._load_compose()
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"
        export_rel = "posttrain/datasets/out/synth/math/train.jsonl"
        with mock.patch.object(
            mod, "resolve_synth_export", return_value=export_rel
        ) as resolve, mock.patch.object(
            mod, "load_models", return_value=self._models()
        ), mock.patch.object(mod, "domain_eval_benchmarks", return_value=[]):
            cfg, meta, stem = mod.compose_payload(
                method="teacher-distill",
                domain_id="math",
                student_id="ministral3-3b-base",
                teacher_id="ministral3-8b-base",
                catalog=self._catalog(),
                track=track,
                data="synth",
            )
        resolve.assert_called_once_with("math", "train")
        self.assertEqual(cfg["dataset"], export_rel)
        self.assertEqual(cfg["conversation_field"], "messages")
        self.assertEqual(cfg["teacher_model"], "mistralai/Ministral-3-8B-Base-2512")
        self.assertEqual(meta["data"], "synth")
        self.assertEqual(
            stem, "ministral3-3b-base__math__teacher-distill__ministral3-8b-base__lora"
        )

    def test_catalog_distill_unchanged(self) -> None:
        mod = self._load_compose()
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"
        with mock.patch.object(
            mod, "resolve_domain_halo_dataset", return_value=["open-r1/OpenR1-Math-220k"]
        ), mock.patch.object(
            mod, "load_models", return_value=self._models()
        ), mock.patch.object(mod, "domain_eval_benchmarks", return_value=[]):
            cfg, meta, stem = mod.compose_payload(
                method="teacher-distill",
                domain_id="math",
                student_id="ministral3-3b-base",
                teacher_id="ministral3-8b-base",
                catalog=self._catalog(),
                track=track,
                data="catalog",
            )
        self.assertEqual(cfg["dataset"], ["open-r1/OpenR1-Math-220k"])
        self.assertEqual(cfg["teacher_model"], "mistralai/Ministral-3-8B-Base-2512")
        self.assertEqual(meta["data"], "catalog")
        self.assertIn("teacher-distill", stem)

    def test_data_synth_refuses_dpo(self) -> None:
        mod = self._load_compose()
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"
        with self.assertRaises(ValueError) as ctx:
            mod.compose_payload(
                method="dpo",
                domain_id="math",
                student_id="ministral3-3b-base",
                teacher_id=None,
                catalog=self._catalog(),
                track=track,
                data="synth",
            )
        self.assertIn("--data synth", str(ctx.exception))


class ComposeAdapter(unittest.TestCase):
    def _load_compose(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "compose_config_adapter_under_test",
            POSTTRAIN / "scripts" / "compose_config.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    def _payload(self, mod, *, method: str = "sft", adapter: str = "lora"):
        catalog = {
            "domains": {
                "math": {
                    "halo_ready": True,
                    "halo_dataset": ["open-r1/OpenR1-Math-220k"],
                    "train_sources": [],
                    "eval_benchmarks": [],
                }
            },
            "entries": [],
        }
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"
        with mock.patch.object(
            mod,
            "load_models",
            return_value={
                "students": {
                    "ministral3-8b-instruct": {
                        "model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512",
                        "tokenizer_family": "mistral",
                    }
                }
            },
        ), mock.patch.object(mod, "domain_eval_benchmarks", return_value=[]):
            return mod.compose_payload(
                method=method,
                domain_id="math",
                student_id="ministral3-8b-instruct",
                teacher_id=None,
                catalog=catalog,
                track=track,
                adapter=adapter,
            )

    def test_lora_keeps_template_learning_rate(self) -> None:
        mod = self._load_compose()
        cfg, meta, stem = self._payload(mod, adapter="lora")
        self.assertTrue(cfg["use_peft"])
        self.assertNotIn("load_in_4bit", cfg)
        self.assertEqual(cfg["learning_rate"], 1.0e-4)
        self.assertEqual(meta["adapter"], "lora")
        self.assertEqual(stem, "ministral3-8b-instruct__math__sft__lora")

    def test_qlora_adds_bitsandbytes_flags(self) -> None:
        mod = self._load_compose()
        cfg, meta, stem = self._payload(mod, adapter="qlora")
        self.assertTrue(cfg["use_peft"])
        self.assertTrue(cfg["load_in_4bit"])
        self.assertTrue(cfg["use_bnb_nested_quant"])
        self.assertEqual(cfg["learning_rate"], 1.0e-4)
        self.assertEqual(meta["adapter"], "qlora")
        self.assertTrue(stem.endswith("__qlora"))

    def test_full_sft_drops_lora_and_lowers_lr(self) -> None:
        mod = self._load_compose()
        cfg, meta, stem = self._payload(mod, adapter="full")
        self.assertFalse(cfg["use_peft"])
        self.assertNotIn("lora_target_modules", cfg)
        self.assertNotIn("load_in_4bit", cfg)
        self.assertEqual(cfg["learning_rate"], 1.0e-5)
        self.assertEqual(meta["adapter"], "full")
        self.assertTrue(stem.endswith("__full"))

    def test_full_dpo_keeps_preference_learning_rate(self) -> None:
        mod = self._load_compose()
        with mock.patch.object(
            mod, "resolve_synth_export", return_value="posttrain/datasets/out/synth/math/dpo.jsonl"
        ):
            cfg, meta, stem = self._payload(mod, method="dpo", adapter="full")
        self.assertFalse(cfg["use_peft"])
        self.assertEqual(cfg["learning_rate"], 5.0e-6)
        self.assertEqual(meta["adapter"], "full")
        self.assertTrue(stem.endswith("__dpo__full"))


if __name__ == "__main__":
    unittest.main()
