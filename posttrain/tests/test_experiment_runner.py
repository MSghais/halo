"""Experiment stages reuse completed calls and preserve matched scoring settings."""

import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch


def load_runner():
    modal = types.ModuleType("modal")
    application = Mock()
    application.function.side_effect = lambda **kwargs: lambda function: function
    application.local_entrypoint.side_effect = lambda **kwargs: lambda function: function
    modal.App = Mock(return_value=application)
    modal.Secret = Mock()
    modal.FunctionCall = Mock()
    package = types.ModuleType("posttrain.modal")
    package.halo_app = Mock()
    package.release_app = Mock()
    package.release_app.baseline_lookup_for.return_value.remote.return_value = None
    path = Path(__file__).resolve().parents[1] / "modal" / "experiment_app.py"
    spec = importlib.util.spec_from_file_location("experiment_runner_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modal": modal, "posttrain.modal": package}), patch(
        "posttrain.layout.load_track", return_value=Mock(name="mistral")
    ):
        spec.loader.exec_module(module)
    return module


class ExperimentRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = load_runner()

    def test_refreshes_both_training_stages_only(self):
        for key in ("train-0", "train", "baseline-1234"):
            with self.subTest(key=key), patch.object(self.runner, "_save"), patch.object(
                self.runner, "refresh_local"
            ) as refresh:
                function = Mock()
                function.spawn.return_value.get.return_value = {"trackio": {"project": "ft-mistral"}}
                self.runner._call(Path("unused"), {"results": {}}, key, function)
                self.assertEqual(refresh.call_count, int(key.startswith("train")))

    def test_completed_stage_does_not_launch_or_fetch_again(self):
        function = Mock()
        result = {"run_id": "saved-run"}
        state = {"results": {"train": result}}
        with patch.object(self.runner, "_save") as save:
            self.assertEqual(self.runner._call(Path("unused"), state, "train", function), result)
        function.spawn.assert_not_called()
        save.assert_not_called()

    def test_pending_call_is_persisted_before_waiting(self):
        function = Mock()
        call = function.spawn.return_value
        call.object_id = "fc-existing"
        state = {"results": {}}
        snapshots = []

        def save(root, current):
            snapshots.append(dict(current.get("pending", {})))

        def get():
            self.assertEqual(snapshots, [{"key": "train", "call_id": "fc-existing"}])
            return {"run_id": "trained"}

        call.get.side_effect = get
        with patch.object(self.runner, "_save", side_effect=save):
            self.runner._call(Path("unused"), state, "train", function, method="sft")
        function.spawn.assert_called_once_with(method="sft")
        self.assertNotIn("pending", state)
        self.assertEqual(state["results"]["train"], {"run_id": "trained"})

    def test_resume_retrieves_existing_call_without_duplicate_training(self):
        function = Mock()
        state = {"results": {}, "pending": {"key": "train", "call_id": "fc-existing"}}
        call = Mock()
        call.get.return_value = {"run_id": "trained"}
        with patch.object(self.runner.modal.FunctionCall, "from_id", return_value=call) as restore, patch.object(
            self.runner, "_save"
        ):
            self.runner._call(Path("unused"), state, "train", function)
        restore.assert_called_once_with("fc-existing")
        function.spawn.assert_not_called()

    def test_pending_other_stage_refuses_out_of_order_resume(self):
        state = {"results": {}, "pending": {"key": "baseline-1", "call_id": "fc-existing"}}
        function = Mock()
        with self.assertRaisesRegex(ValueError, "baseline-1"):
            self.runner._call(Path("unused"), state, "train", function)
        function.spawn.assert_not_called()

    def test_retry_refuses_pending_and_successful_calls(self):
        for status in ("PENDING", "SUCCESS"):
            state = {"results": {}, "pending": {"key": "train", "call_id": "fc-existing"}}
            call = Mock()
            call.get_call_graph.return_value = [types.SimpleNamespace(status=types.SimpleNamespace(name=status))]
            with self.subTest(status=status), patch.object(
                self.runner.modal.FunctionCall, "from_id", return_value=call
            ), patch.object(self.runner, "_save") as save, self.assertRaisesRegex(ValueError, "confirmed failed"):
                self.runner._retry_pending(Path("unused"), state)
            self.assertEqual(state["pending"]["call_id"], "fc-existing")
            self.assertNotIn("failed_calls", state)
            save.assert_not_called()

    def test_retry_archives_failed_call_before_clearing_pending(self):
        history = {"key": "baseline-1", "call_id": "fc-older", "status": "TIMEOUT"}
        state = {
            "results": {}, "failed_calls": [history],
            "pending": {"key": "train", "call_id": "fc-existing"},
        }
        call = Mock()
        call.get_call_graph.return_value = [types.SimpleNamespace(status=types.SimpleNamespace(name="FAILURE"))]
        root = Path("unused")
        with patch.object(self.runner.modal.FunctionCall, "from_id", return_value=call), patch.object(
            self.runner, "_save"
        ) as save:
            self.runner._retry_pending(root, state)
        self.assertNotIn("pending", state)
        self.assertEqual(state["failed_calls"], [
            history, {"key": "train", "call_id": "fc-existing", "status": "FAILURE"},
        ])
        save.assert_called_once_with(root, state)

    def test_baseline_and_checkpoint_use_identical_spec_and_pinned_tokenizer(self):
        state = {
            "experiment_id": "experiment",
            "training_config": "model_name_or_path: org/model\nmodel_revision: pinned-sha\n",
            "eval_spec": {
                "seeds": [13, 17], "tasks": ["gsm8k", "ifeval"], "limit": 50,
                "num_fewshot": 0, "batch_size": "auto", "apply_chat_template": True,
            },
            "results": {"train": {"run_id": "trained-run"}},
        }
        calls = []

        def capture(root, state, key, function, **kwargs):
            calls.append((key, kwargs))
            return {"seed": kwargs["seed"]}

        with patch.object(self.runner, "_call", side_effect=capture):
            self.runner._score(Path("unused"), state, "baseline")
            self.runner._score(Path("unused"), state, "trained")
        for before, after in zip(calls[:2], calls[2:], strict=True):
            self.assertEqual(before[1]["model"], "org/model")
            self.assertEqual(after[1]["run_id"], "trained-run")
            for key in (
                "tasks", "seed", "limit", "num_fewshot", "batch_size", "apply_chat_template",
                "base_model", "model_revision", "tokenizer", "tokenizer_revision",
            ):
                self.assertEqual(before[1][key], after[1][key], key)
            self.assertEqual(before[1]["tokenizer_revision"], "pinned-sha")
            self.assertTrue(before[1]["reuse_baseline"])
            self.assertNotIn("reuse_baseline", after[1])

    def test_cpu_baseline_hit_skips_gpu_and_preserves_resume(self):
        state = {
            "experiment_id": "cpu", "baseline_model": "org/model", "baseline_revision": "a" * 40,
            "eval_spec": {"seeds": [13], "tasks": ["gsm8k"], "limit": 5, "num_fewshot": 0,
                          "batch_size": "auto", "apply_chat_template": True},
            "results": {},
        }
        root = Path("unused")
        app = self.runner.release_app
        hit = {"seed": 13, "cache": {"hit": True}}
        with patch.object(app, "baseline_lookup_for") as lookup, patch.object(
            app, "evaluator_for"
        ) as gpu, patch.object(self.runner, "_save") as save:
            lookup.return_value.remote.return_value = hit
            self.assertEqual(self.runner._score(root, state, "baseline"), [hit])
            gpu.assert_not_called()
            save.assert_called_once_with(root, state)
            self.assertEqual(self.runner._score(root, state, "baseline"), [hit])
            lookup.return_value.remote.assert_called_once()
            gpu.return_value.spawn.assert_not_called()

    def test_cpu_baseline_miss_and_forced_rerun_use_gpu(self):
        for reuse in (True, False):
            state = {
                "experiment_id": "cpu", "baseline_model": "org/model", "baseline_revision": "a" * 40,
                "eval_spec": {"seeds": [13], "tasks": ["gsm8k"], "limit": 5, "num_fewshot": 0,
                              "batch_size": "auto", "apply_chat_template": True},
                "results": {},
            }
            with patch.object(self.runner.release_app, "baseline_lookup_for") as lookup, patch.object(
                self.runner, "_call", return_value={"seed": 13}
            ) as gpu:
                lookup.return_value.remote.return_value = None
                self.runner._score(Path("unused"), state, "baseline", reuse_baseline=reuse)
                self.assertEqual(lookup.call_count, int(reuse))
                gpu.assert_called_once()
                if reuse:
                    self.assertEqual(lookup.return_value.remote.call_args.kwargs, gpu.call_args.kwargs)

    def test_training_logs_to_trackio_unless_disabled(self):
        from posttrain.layout import load_track

        track = load_track("mistral")
        cases = (
            ({}, True, False),
            ({"trackio": False}, False, True),
            ({"report_to_none": True}, False, True),
            ({"rerun_baseline": True}, True, False),
            ({"train_limit": "100", "heldout_limit": "full", "eval_limit": "full"}, True, False),
            ({"train_limit": "full", "heldout_limit": "10", "eval_limit": "7"}, True, False),
        )
        for extra, expect_trackio, expect_none in cases:
            with self.subTest(extra or "default"):
                self._assert_train_logging(track, extra, expect_trackio, expect_none)

    def test_compare_refuses_an_evaluating_config_without_heldout_loss(self):
        from posttrain.layout import load_track

        with self.assertRaisesRegex(ValueError, "no held-out loss"):
            self._assert_train_logging(load_track("mistral"), {}, True, False, train_result={"run_id": "r"})

    def test_stack_evaluates_and_publishes_the_same_standalone_export(self):
        revision = "a" * 40
        base = "org/student"
        first_export = "/runs/first/merged/output-" + revision
        final_export = "/runs/final/merged/output"
        stages = [
            {"method": method, "config": f"{method}.yaml", "max_steps": 2,
             "config_text": f"model_name_or_path: {base}\nuse_peft: true\n"}
            for method in ("sft", "dpo")
        ]
        spec = {
            "seeds": [13], "tasks": ["insurance_fr"], "limit": 0,
            "num_fewshot": 0, "batch_size": "auto", "apply_chat_template": True,
        }
        calls = {}
        results = {
            "train-0": {"run_id": "first"},
            "merge-0": first_export,
            "train": {"run_id": "final", "student_id": "student", "domain": "insurance"},
            "merge-final": final_export,
        }

        def capture(root, state, key, function, **kwargs):
            calls[key] = kwargs
            subject = "baseline" if key.startswith("baseline-") else "run"
            result = results.get(key, {"subject": subject, "seed": kwargs.get("seed")})
            state["results"][key] = result
            return result

        def card(args, *, out):
            meta = json.loads((out.parent / "meta.json").read_text())
            self.assertEqual((meta["base_model"], meta["base_revision"]), (base, revision))
            self.assertEqual(meta["artifact_kind"], "merged")
            self.assertEqual(meta["stages"], [
                {"method": "sft", "adapter": "lora"}, {"method": "dpo", "adapter": "lora"},
            ])
            out.write_text("card")
            return out, None

        with tempfile.TemporaryDirectory() as temporary, patch.object(
            self.runner, "POSTTRAIN_DIR", Path(temporary)
        ), patch.object(self.runner, "_save", side_effect=self.runner._write_artifacts), patch.object(
            self.runner, "_call", side_effect=capture
        ), patch.object(self.runner.resolve_model_revision, "remote", return_value=revision, create=True), patch.object(
            self.runner.halo_app.remote_parse_config, "remote", return_value="PASS\n"
        ), patch.object(
            self.runner.halo_app, "_push_settings", return_value={"push": True, "repo": "", "public": False}
        ), patch.object(
            self.runner.release_app.remote_card_context, "remote",
            return_value={"repo_id": "org/student-insurance-sft-lora-dpo-lora", "weights_bytes": 1024}
        ) as context, patch.object(
            self.runner.release_app.remote_publish, "remote", return_value={"repo_id": "org/stack", "commit": "1"}
        ) as publish, patch.object(
            self.runner, "compare_evaluations", side_effect=lambda before, after: {"schema": "halo-comparison/v1"}
        ) as compare, patch("posttrain.scripts.build_model_card.write_card_artifacts", side_effect=card), redirect_stdout(io.StringIO()):
            self.runner._run_stack(
                stages=stages, request={"methods": ["sft", "dpo"]}, spec=spec, stage="all", resume="",
                retry_failed=False, report_to_none=True, trackio=False, trackio_run="stable",
                rerun_baseline=False, train_limit="", heldout_limit="",
            )

        self.assertEqual(calls["merge-0"]["base_revision"], revision)
        second = self.runner.YAML(typ="safe").load(calls["train"]["config_text"])
        self.assertEqual(second["model_name_or_path"], first_export)
        self.assertNotIn("model_revision", second)
        self.assertEqual(calls["baseline-13"]["model_revision"], revision)
        self.assertEqual(calls["intermediate-13"]["checkpoint_path"], first_export)
        self.assertEqual(calls["trained-13"]["checkpoint_path"], final_export)
        self.assertEqual(calls["trained-13"]["tokenizer_revision"], revision)
        self.assertEqual(context.call_args.kwargs["checkpoint_path"], final_export)
        self.assertEqual(publish.call_args.kwargs["checkpoint_path"], final_export)
        self.assertEqual(compare.call_count, 3)

    def _assert_train_logging(self, track, extra, expect_trackio, expect_none, train_result=None):
        revision = Mock()
        revision.remote.return_value = "a" * 40
        parser = Mock()
        parser.remote.return_value = "PASS\n"
        call = Mock()
        call.object_id = "fc-train"
        reuse = []
        call.get.return_value = train_result or {
            "run_id": "trained-run", "heldout_loss": {"base": 1.5, "trained": 1.2},
        }
        snapshots = []

        def save(root, state):
            snapshots.append({
                "trackio": state["request"]["trackio"],
                "training_config": state["training_config"],
                "eval_limit": state["eval_spec"]["limit"],
            })

        def score(root, state, subject, reuse_baseline=True):
            reuse.append((subject, reuse_baseline))
            for seed in state["eval_spec"]["seeds"]:
                state["results"][f"{subject}-{seed}"] = {"seed": seed}

        with patch.object(self.runner, "TRACK", track), patch.object(
            self.runner, "resolve_model_revision", revision
        ), patch.object(self.runner.halo_app, "remote_parse_config", parser), patch.object(
            self.runner.halo_app.remote_launch, "spawn", return_value=call
        ) as spawn, patch.object(self.runner, "_save", side_effect=save), patch.object(
            self.runner, "_score", side_effect=score
        ), patch.object(self.runner, "compare_evaluations", return_value={"delta": 0}):
            with redirect_stdout(io.StringIO()):
                self.runner.run(
                    "sft_math_ministral3_8b_instruct.yaml",
                    "posttrain/tracks/mistral/evals/math-smoke.yaml",
                    max_steps=1,
                    **extra,
                )
        self.assertEqual(reuse[0], ("baseline", not extra.get("rerun_baseline", False)))
        self.assertEqual(spawn.call_args.kwargs["trackio"], expect_trackio)
        self.assertEqual(spawn.call_args.kwargs["report_to_none"], expect_none)
        self.assertFalse(spawn.call_args.kwargs["push_settings"]["push"])
        self.assertEqual(spawn.call_args.kwargs["train_limit"], extra.get("train_limit", ""))
        self.assertEqual(spawn.call_args.kwargs["heldout_limit"], extra.get("heldout_limit", ""))
        for name in ("train_limit", "heldout_limit"):
            self.assertEqual(parser.remote.call_args.kwargs[name], spawn.call_args.kwargs[name])
        expected_limit = {"full": 0, "7": 7}.get(extra.get("eval_limit"), 50)
        self.assertEqual(snapshots[0]["eval_limit"], expected_limit)
        self.assertEqual(parser.remote.call_args.args[2], expect_trackio)
        self.assertEqual(snapshots[0]["trackio"], expect_trackio)
        loaded = self.runner.YAML(typ="safe").load(snapshots[0]["training_config"])
        self.assertEqual(loaded["report_to"], "none")


if __name__ == "__main__":
    unittest.main()
