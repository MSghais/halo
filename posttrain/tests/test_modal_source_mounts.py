"""Imported Modal apps use the filtered image mount instead of walking posttrain again."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import modal


class SourceMountTests(unittest.TestCase):
    def test_file_entrypoint_keeps_only_its_own_implicit_source(self):
        path = Path(__file__).resolve().parents[1] / "modal" / "experiment_app.py"
        spec = importlib.util.spec_from_file_location("experiment_app", path)
        entry = importlib.util.module_from_spec(spec)
        apps = {}
        original = modal.App

        def record(name, **kwargs):
            apps[name] = kwargs.get("include_source", True)
            return original(name, **kwargs)

        with patch.dict(os.environ, POSTTRAIN_TRACK="qwen", POSTTRAIN_STUDENT="qwen4-35b-a3b",
                        POSTTRAIN_MOUNT_CONFIGS=""), patch.dict(sys.modules, {"experiment_app": entry}), patch.object(
            modal, "App", side_effect=record
        ), patch.object(sys, "path", sys.path.copy()):
            for name in ("posttrain.modal", "posttrain.modal.halo_app", "posttrain.modal.release_app"):
                sys.modules.pop(name, None)
            spec.loader.exec_module(entry)
        self.assertTrue(apps["halo-competition-experiments"])
        self.assertFalse(apps["halo-competition"])
        self.assertFalse(apps["halo-competition-release"])
