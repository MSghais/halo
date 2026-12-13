"""Agent-trace converter: event folding and the held-out split (no Hub calls)."""

from __future__ import annotations

import hashlib
import unittest

from posttrain.datasets.agent_traces import RenderOptions, events_to_messages, heldout_bucket


class HeldoutBucketTest(unittest.TestCase):
    def test_first_n_sample_is_not_all_heldout(self) -> None:
        # resolve_hub_files keeps the first n files by unsalted sha256 of the path.
        names = [f"session/cat{i % 7}/{i:05d}.jsonl" for i in range(4000)]
        ordered = sorted(names, key=lambda f: hashlib.sha256(f.encode("utf-8")).hexdigest())
        sample = ordered[:200]
        held = sum(heldout_bucket(f, 0.05) for f in sample)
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


if __name__ == "__main__":
    unittest.main()
