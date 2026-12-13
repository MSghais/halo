"""Inkling-2-Mini baseline scoring loads through Halo, never AutoQuantizationConfig."""

from __future__ import annotations

import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


def _stub_halo_loader(load_fn):
    """Host tests cannot import Halo; plant the loader the evaluator imports."""
    modules = {}
    for name in (
        "halo",
        "halo.distributed",
        "halo.distributed.parallelism_config",
        "halo.model_loading",
        "halo.model_loading.parallel",
        "halo.model_loading.parallel.loader",
    ):
        modules[name] = types.ModuleType(name)
    modules["halo.distributed.parallelism_config"].ParallelismConfig = Mock(
        return_value=Mock(name="pc")
    )
    modules["halo.model_loading.parallel.loader"].load_distributed_model = load_fn
    return modules


class Inkling2EvalTests(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, POSTTRAIN_TRACK="inkling", POSTTRAIN_STUDENT="inkling2-mini"):
            self.app = importlib.import_module("posttrain.modal.release_app")

    def test_modelopt_config_uses_halo_loader(self):
        """A release that claims modelopt must take the Halo path, not lm-eval's string load."""
        config = SimpleNamespace(
            model_type="inkling2_loop",
            quantization_config={"quant_method": "modelopt"},
        )
        model = Mock(name="halo_model")
        model.eval.return_value = model
        tokenizer = Mock(name="tokenizer", pad_token=None)
        load_fn = Mock(return_value=(model, tokenizer))
        loaded = Mock(name="hflm")
        lm_eval = Mock()
        lm_eval.simple_evaluate.return_value = {"results": {}, "samples": {}}
        hflm_mod = types.ModuleType("lm_eval.models.huggingface")
        hflm_mod.HFLM = Mock(return_value=loaded)

        with (
            patch.object(self.app, "HUB_DIR", Path("/tmp")),
            patch("transformers.AutoConfig.from_pretrained", return_value=config),
            patch("lm_eval.tasks.TaskManager", return_value=Mock()),
            patch.dict(
                sys.modules,
                {
                    **_stub_halo_loader(load_fn),
                    "lm_eval.models": types.ModuleType("lm_eval.models"),
                    "lm_eval.models.huggingface": hflm_mod,
                },
            ),
            patch.object(self.app, "_ensure_composite_lm") as composite,
        ):
            self.app._score_tasks(
                lm_eval,
                {"kind": "hub", "pretrained": "thinkingmachines/Inkling-2-Mini"},
                "",
                "",
                "",
                ["cti_mcq"],
                {},
                "1",
                0,
                1,
                False,
                1234,
                None,
            )

        load_fn.assert_called_once()
        self.assertEqual(load_fn.call_args.args[0], "thinkingmachines/Inkling-2-Mini")
        self.assertEqual(tokenizer.pad_token, "<|endoftext|>")
        hflm_mod.HFLM.assert_called_once()
        self.assertIs(hflm_mod.HFLM.call_args.kwargs["pretrained"], model)
        self.assertIs(hflm_mod.HFLM.call_args.kwargs["tokenizer"], tokenizer)
        call = lm_eval.simple_evaluate.call_args
        self.assertIs(call.kwargs["model"], loaded)
        self.assertIsNone(call.kwargs["model_args"])
        # String-path composite backend would hit AutoQuantizationConfig.from_dict on modelopt.
        composite.assert_not_called()

    def test_adapter_wraps_peft(self):
        config = SimpleNamespace(
            model_type="inkling2_loop",
            quantization_config={"quant_method": "modelopt"},
        )
        model = Mock(name="base")
        model.eval.return_value = model
        adapted = Mock(name="adapted")
        adapted.eval.return_value = adapted
        tokenizer = Mock(pad_token="<|endoftext|>")
        load_fn = Mock(return_value=(model, tokenizer))
        peft = types.ModuleType("peft")
        peft.PeftModel = Mock()
        peft.PeftModel.from_pretrained = Mock(return_value=adapted)
        loaded = Mock(name="hflm")
        lm_eval = Mock()
        lm_eval.simple_evaluate.return_value = {"results": {}, "samples": {}}
        hflm_mod = types.ModuleType("lm_eval.models.huggingface")
        hflm_mod.HFLM = Mock(return_value=loaded)

        with (
            patch.object(self.app, "HUB_DIR", Path("/tmp")),
            patch("transformers.AutoConfig.from_pretrained", return_value=config),
            patch("lm_eval.tasks.TaskManager", return_value=Mock()),
            patch.dict(
                sys.modules,
                {
                    **_stub_halo_loader(load_fn),
                    "peft": peft,
                    "lm_eval.models": types.ModuleType("lm_eval.models"),
                    "lm_eval.models.huggingface": hflm_mod,
                },
            ),
        ):
            self.app._score_tasks(
                lm_eval,
                {
                    "kind": "adapter",
                    "pretrained": "thinkingmachines/Inkling-2-Mini",
                    "peft": "/runs/run/output",
                },
                "",
                "",
                "",
                ["cti_mcq"],
                {},
                "1",
                0,
                1,
                False,
                1234,
                None,
            )

        peft.PeftModel.from_pretrained.assert_called_once_with(
            model, "/runs/run/output", is_trainable=False
        )
        self.assertIs(hflm_mod.HFLM.call_args.kwargs["pretrained"], adapted)
        self.assertIs(lm_eval.simple_evaluate.call_args.kwargs["model"], loaded)
        self.assertIsNone(lm_eval.simple_evaluate.call_args.kwargs["model_args"])
