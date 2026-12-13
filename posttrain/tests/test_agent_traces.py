"""Agent traces: rendering, the tool_messages converter, trace_sources and the compose switches
(no Hub calls)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

POSTTRAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POSTTRAIN / "datasets"))

import catalog_lib  # noqa: E402

from posttrain.datasets import convert as convert_mod  # noqa: E402
from posttrain.datasets.agent_traces import (  # noqa: E402
    RenderOptions,
    chat_to_messages,
    events_to_messages,
    heldout_bucket,
)
from posttrain.tests.test_modal_row_limits import load_launcher  # noqa: E402


def _trace_entry(entry_id: str, *, fmt: str = "tool_messages", policy: str = "ok") -> dict:
    return {
        "id": entry_id,
        "train": {
            "hf_path": f"org/{entry_id}",
            "format": fmt,
            "train_policy": policy,
            "halo_dataset": [f"posttrain/datasets/out/{entry_id}.messages.jsonl"],
        },
    }


def _catalog(trace_refs: list[str], entries: list[dict]) -> dict:
    return {
        "domains": {"code": {"halo_ready": True, "halo_dataset": ["org/catalog"], "trace_sources": [{"ref": r} for r in trace_refs]}},
        "entries": entries,
    }


def _write_jsonl(root: Path, rel: str, rows: int) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    path.write_text("".join(json.dumps(row) + "\n" for _ in range(rows)), encoding="utf-8")


class HeldoutBucketTest(unittest.TestCase):
    def test_first_n_sample_is_not_all_heldout(self) -> None:
        # resolve_hub_files keeps the first n files by unsalted sha256 of the path.
        names = [f"session/cat{i % 7}/{i:05d}.jsonl" for i in range(4000)]
        ordered = sorted(names, key=lambda f: hashlib.sha256(f.encode("utf-8")).hexdigest())
        held = sum(heldout_bucket(f, 0.05) for f in ordered[:200])
        self.assertLess(held, 30, "first-n sample collapses into the held-out split")
        self.assertGreater(held, 0)

    def test_fraction_and_stability(self) -> None:
        names = [f"p/{i}.jsonl" for i in range(4000)]
        held = [heldout_bucket(f, 0.05) for f in names]
        self.assertTrue(0.03 < sum(held) / len(names) < 0.07)
        self.assertEqual(held, [heldout_bucket(f, 0.05) for f in names])
        self.assertFalse(any(heldout_bucket(f, 0.0) for f in names))


class EventsToMessagesTest(unittest.TestCase):
    def test_tool_round_trip_and_trailing_trim(self) -> None:
        events = [
            {"type": "system", "content": "You are an auditor."},
            {"type": "user", "message": {"content": "Check foo.c"}},
            {
                "type": "assistant",
                "message": {
                    "model": "m1",
                    "content": [
                        {"type": "thinking", "thinking": "read it"},
                        {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "foo.c"}},
                    ],
                },
            },
            {
                "type": "user",
                "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "int x;"}]},
            },
            {"type": "assistant", "isSidechain": True, "message": {"content": "sub-agent noise"}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "No bug."}]}},
            {"type": "user", "message": {"content": "thanks"}},
        ]
        messages, stats = events_to_messages(events, RenderOptions())
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user", "assistant"])
        self.assertIn("<think>\nread it\n</think>", messages[2]["content"])
        self.assertIn('"name": "Read"', messages[2]["content"])
        self.assertIn('<tool_response name="Read" is_error="false">', messages[3]["content"])
        self.assertNotIn("sub-agent noise", "".join(m["content"] for m in messages))
        self.assertEqual(messages[-1]["content"], "No bug.")
        self.assertEqual(stats.n_tool_calls, 1)
        self.assertEqual(stats.teacher_models, {"m1"})

    def test_too_long_session_is_skipped(self) -> None:
        events = [
            {"type": "user", "message": {"content": "x" * 100}},
            {"type": "assistant", "message": {"content": "y" * 100}},
        ]
        messages, stats = events_to_messages(events, RenderOptions(max_total_chars=50))
        self.assertEqual(messages, [])
        self.assertEqual(stats.total_chars, 200)


class ChatToMessagesTest(unittest.TestCase):
    def test_openai_tool_calls_render_like_events(self) -> None:
        turns = [
            {"role": "system", "content": "Be careful."},
            {"role": "user", "content": "List files"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "use bash",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}},
                    {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": {"command": "pwd"}}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "a.py"},
            {"role": "tool", "tool_call_id": "c2", "content": "/repo"},
            {"role": "assistant", "content": "One file."},
        ]
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]
        messages, stats = chat_to_messages(turns, RenderOptions(), tools=tools)
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user", "assistant"])
        self.assertTrue(messages[0]["content"].startswith("Be careful.\n\nAvailable tools:\n"))
        self.assertIn('"name": "bash"', messages[0]["content"])
        self.assertTrue(messages[2]["content"].startswith("<think>\nuse bash\n</think>"))
        self.assertIn('{"name": "bash", "arguments": {"command": "ls"}}', messages[2]["content"])
        self.assertIn('{"name": "bash", "arguments": {"command": "pwd"}}', messages[2]["content"])
        self.assertEqual(messages[3]["content"].count('<tool_response name="bash" is_error="false">'), 2)
        self.assertEqual(stats.n_tool_calls, 2)

    def test_sharegpt_pretagged_and_toucan_roles(self) -> None:
        sharegpt = [
            {"from": "human", "value": "hi"},
            {"from": "gpt", "value": "<think>plan</think>\n<tool_call>{}</tool_call>"},
            {"from": "tool", "value": "<tool_response>\n{}\n</tool_response>"},
            {"from": "gpt", "value": "done"},
        ]
        messages, _ = chat_to_messages(sharegpt, RenderOptions(keep_thinking=False))
        self.assertEqual(messages[1]["content"], "<tool_call>{}</tool_call>")
        self.assertEqual(messages[2]["content"], "<tool_response>\n{}\n</tool_response>")

        toucan = [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "Checking."},
            {"role": "tool_call", "content": "{'name': 'get_weather', 'arguments': '{\"city\": \"Paris\"}'}"},
            {"role": "tool_response", "content": "Sunny"},
            {"role": "assistant", "content": "It is sunny."},
        ]
        messages, stats = chat_to_messages(toucan, RenderOptions())
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant"])
        self.assertIn('"arguments": {"city": "Paris"}', messages[1]["content"])
        self.assertIn('<tool_response name="get_weather"', messages[2]["content"])
        self.assertEqual(stats.tool_names, {"get_weather": 1})

    def test_unknown_role_raises(self) -> None:
        with self.assertRaises(ValueError):
            chat_to_messages([{"role": "narrator", "content": "x"}])


class ConvertToolMessagesTest(unittest.TestCase):
    def test_filter_limit_json_column_and_meta(self) -> None:
        def row(i: int, ok: bool) -> dict:
            turns = [{"role": "user", "content": f"task {i}"}, {"role": "assistant", "content": f"answer {i}"}]
            return {"id": str(i), "ok": ok, "traj": json.dumps(turns)}

        rows = [row(0, False), row(1, True), {"id": "bad", "ok": True, "traj": "not json"}, row(2, True), row(3, True)]
        seen: dict = {}

        def rows_fn(hf_path: str, **kwargs: object) -> list[dict]:
            seen.update(kwargs, hf_path=hf_path)
            return rows

        entry = _trace_entry("t")
        entry["train"].update(data_files="x/*.jsonl", convert={"column": "traj", "keep_if": {"ok": True}, "id_column": "id"})
        with tempfile.TemporaryDirectory() as tmp:
            out = convert_mod.convert_tool_messages(
                entry, n=2, out_dir=Path(tmp), opts=RenderOptions(), heldout_frac=0.0, rows_fn=rows_fn
            )
            written = [json.loads(line) for line in out.read_text().splitlines()]
            meta = json.loads((Path(tmp) / "t.messages.meta.json").read_text())
        self.assertEqual(seen["data_files"], "x/*.jsonl")
        self.assertEqual([r["messages"][0]["content"] for r in written], ["task 1", "task 2"])
        self.assertEqual(meta["counts"]["skipped_filter"], 1)
        self.assertEqual(meta["counts"]["skipped_error"], 1)
        self.assertEqual(meta["counts"]["train"], 2)


class TraceSourcesTest(unittest.TestCase):
    def test_entries_refuse_non_trace_and_unreviewed_sources(self) -> None:
        good = _trace_entry("good")
        self.assertEqual(catalog_lib.domain_trace_entries(_catalog(["good"], [good]), "code"), [good])
        for bad in (_trace_entry("bad", fmt="messages"), _trace_entry("bad", policy="review_required")):
            with self.assertRaises(ValueError):
                catalog_lib.domain_trace_entries(_catalog(["bad"], [bad]), "code")
        with self.assertRaises(ValueError):
            catalog_lib.domain_trace_entries(_catalog(["missing"], []), "code")

    def test_resolve_requires_converted_rows(self) -> None:
        catalog = _catalog(["a", "b"], [_trace_entry("a"), _trace_entry("b")])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(catalog_lib, "REPO_ROOT", Path(tmp)):
            _write_jsonl(Path(tmp), "posttrain/datasets/out/a.messages.jsonl", 3)
            with self.assertRaisesRegex(ValueError, "convert.py --entry b"):
                catalog_lib.resolve_domain_trace_dataset(catalog, "code")
            _write_jsonl(Path(tmp), "posttrain/datasets/out/b.messages.jsonl", 1)
            self.assertEqual(
                catalog_lib.resolve_domain_trace_dataset(catalog, "code"),
                ["posttrain/datasets/out/a.messages.jsonl", "posttrain/datasets/out/b.messages.jsonl"],
            )


class ComposeTracesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("compose_config_traces", POSTTRAIN / "scripts" / "compose_config.py")
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)

    def _compose(self, **kwargs: object) -> tuple[dict, dict, str]:
        mod = self.mod
        track = mock.Mock()
        track.configs_dir = POSTTRAIN / "tracks" / "mistral" / "configs"
        track.name = "mistral"
        students = {"s": {"model_name_or_path": "org/s", "tokenizer_family": "f"}}
        with mock.patch.object(mod, "load_models", return_value={"students": students}), mock.patch.object(
            mod, "load_template", return_value={"conversation_field": "messages"}
        ), mock.patch.object(mod, "domain_eval_benchmarks", return_value=[]):
            return mod.compose_payload(
                method=kwargs.pop("method", "sft"), domain_id="code", student_id="s", teacher_id=None,
                catalog=_catalog(["a"], [_trace_entry("a")]), track=track, **kwargs,
            )

    def test_mix_and_traces_only(self) -> None:
        trace = "posttrain/datasets/out/a.messages.jsonl"
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(catalog_lib, "REPO_ROOT", Path(tmp)):
            _write_jsonl(Path(tmp), trace, 2)
            cfg, meta, stem = self._compose(traces_mix="domain")
            self.assertEqual(cfg["dataset"], ["org/catalog", trace])
            self.assertEqual(meta["trace_dataset"], [trace])
            self.assertTrue(stem.endswith("__lora__traces"))
            cfg, meta, stem = self._compose(data="traces")
            self.assertEqual(cfg["dataset"], [trace])
            self.assertEqual(meta["traces_mix"], "none")
            plain, _, plain_stem = self._compose()
            self.assertEqual(plain["dataset"], ["org/catalog"])
            self.assertFalse(plain_stem.endswith("traces"))

    def test_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(catalog_lib, "REPO_ROOT", Path(tmp)):
            with self.assertRaisesRegex(ValueError, "convert.py --entry a"):
                self._compose(traces_mix="domain")
            with self.assertRaisesRegex(ValueError, "needs --data catalog"):
                self._compose(traces_mix="domain", data="synth")
            with self.assertRaisesRegex(ValueError, "not supported for method 'dpo'"):
                self._compose(data="traces", method="dpo")


class DataSourceTest(unittest.TestCase):
    def test_trace_runs_get_their_own_hub_suffix(self) -> None:
        source = load_launcher()._data_source
        self.assertIsNone(source({"data": "catalog", "synth_mix": "none", "traces_mix": "none"}))
        self.assertEqual(source({"data": "traces"}), "traces-only")
        self.assertEqual(source({"data": "catalog", "traces_mix": "domain"}), "hf-traces")
        self.assertEqual(source({"data": "catalog", "synth_mix": "train", "traces_mix": "domain"}), "hf-synth-train-traces")
        self.assertEqual(source({"data": "catalog", "synth_mix": "train"}), "hf-synth-train")


if __name__ == "__main__":
    unittest.main()
