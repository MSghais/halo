"""OpenAI-compatible provider registry, endpoint resolution and the chat client."""

import os
import unittest
from dataclasses import replace
from unittest.mock import patch

from posttrain.providers import ChatClient, load_providers, resolve_endpoint, resolve_model
from posttrain.providers.client import message_text
from posttrain.tests.test_aa_judge import FakeJudge


class EndpointTests(unittest.TestCase):
    def test_every_provider_names_its_own_key_variable(self):
        keys = {name: row["api_key_env"] for name, row in load_providers().items()}
        self.assertEqual(keys["baseten"], "BASETEN_API_KEY")
        self.assertEqual(keys["nebius"], "NEBIUS_API_KEY")
        self.assertEqual(len(set(keys.values())), len(keys))

    def test_key_comes_from_the_providers_variable(self):
        got = resolve_endpoint("baseten", env={"BASETEN_API_KEY": "bk", "NEBIUS_API_KEY": "nk"})
        self.assertEqual(got.api_key, "bk")
        self.assertEqual(got.base_url, "https://inference.baseten.co/v1")

    def test_explicit_fields_override_the_row(self):
        got = resolve_endpoint("nebius", model="m", base_url="http://x/v1/", api_key="k", env={})
        self.assertEqual((got.model, got.base_url, got.api_key), ("m", "http://x/v1", "k"))

    def test_deepseek_is_the_default_of_both_hosted_providers(self):
        for provider in ("baseten", "nebius"):
            self.assertTrue(resolve_model(provider).startswith("deepseek-ai/"))

    def test_missing_key_names_the_variable(self):
        with self.assertRaisesRegex(ValueError, "NEBIUS_API_KEY"):
            resolve_endpoint("nebius", env={})

    def test_provider_without_a_default_model_needs_one(self):
        with self.assertRaisesRegex(ValueError, "no default model"):
            resolve_endpoint("openai", api_key="k", env={})

    def test_openrouter_refuses_data_collection(self):
        got = resolve_endpoint("openrouter", model="z-ai/glm-5.4", env={"OPENROUTER_API_KEY": "ok"})
        self.assertEqual(got.base_url, "https://openrouter.ai/api/v1")
        self.assertEqual(got.extra_body["provider"]["data_collection"], "deny")
        self.assertEqual(resolve_endpoint("nebius", env={"NEBIUS_API_KEY": "k"}).extra_body, {})

    def test_unknown_provider_fails_loud(self):
        with self.assertRaisesRegex(ValueError, "not one of"):
            resolve_endpoint("nope", api_key="k", env={})

    def test_default_env_is_the_process_environment(self):
        with patch.dict(os.environ, {"NEBIUS_API_KEY": "from-env"}):
            self.assertEqual(resolve_endpoint("nebius").api_key, "from-env")


class ChatClientTests(unittest.TestCase):
    def _client(self, fake, **kwargs):
        endpoint = resolve_endpoint("openai", model="m", base_url=fake.env["JUDGE_BASE_URL"], api_key="k", env={})
        return ChatClient(endpoint, **kwargs)

    def test_accepts_a_prompt_or_a_message_list_and_counts_tokens(self):
        fake = FakeJudge(["one", "two"])
        self.addCleanup(fake.close)
        client = self._client(fake)
        self.assertEqual(client.complete("hi"), "one")
        self.assertEqual(client.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]), "two")
        self.assertEqual(fake.requests[0]["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual([m["role"] for m in fake.requests[1]["messages"]], ["system", "user"])
        self.assertEqual(client.usage, {"calls": 2, "retries": 0, "prompt_tokens": 200, "completion_tokens": 14})

    def test_server_errors_are_retried_and_counted(self):
        fake = FakeJudge(["ok"], fail_first=2)
        self.addCleanup(fake.close)
        client = self._client(fake)
        with patch("posttrain.providers.client.time.sleep"):
            self.assertEqual(client.complete("p"), "ok")
        self.assertEqual((client.usage["calls"], client.usage["retries"]), (1, 2))

    def test_gives_up_after_the_retry_budget(self):
        fake = FakeJudge([], fail_first=5)
        self.addCleanup(fake.close)
        with patch("posttrain.providers.client.time.sleep"), self.assertRaisesRegex(RuntimeError, "unreachable after 3"):
            self._client(fake, retries=3).complete("p")

    def test_extra_body_is_sent_and_caller_fields_win(self):
        fake = FakeJudge(["ok"])
        self.addCleanup(fake.close)
        endpoint = resolve_endpoint(
            "openrouter", model="m", base_url=fake.env["JUDGE_BASE_URL"], api_key="k", env={}
        )
        endpoint = replace(endpoint, extra_body={**endpoint.extra_body, "model": "stale", "temperature": 1.0})
        ChatClient(endpoint).complete("p", temperature=0.0)
        self.assertEqual(fake.requests[0]["provider"]["data_collection"], "deny")
        self.assertEqual(fake.requests[0]["model"], "m")
        self.assertEqual(fake.requests[0]["temperature"], 0.0)

    def test_client_error_is_not_retried(self):
        fake = FakeJudge([])
        self.addCleanup(fake.close)
        endpoint = resolve_endpoint("openai", model="m", base_url=fake.env["JUDGE_BASE_URL"] + "/missing", api_key="k", env={})
        with patch("posttrain.providers.client.time.sleep") as sleep, self.assertRaisesRegex(RuntimeError, "HTTP 404"):
            ChatClient(endpoint).complete("p")
        sleep.assert_not_called()

    def test_sends_effort_and_response_format_only_when_given(self):
        fake = FakeJudge(["a", "b"])
        self.addCleanup(fake.close)
        client = self._client(fake)
        client.complete("p")
        client.complete("p", response_format={"type": "json_object"}, reasoning_effort="low")
        self.assertNotIn("reasoning_effort", fake.requests[0])
        self.assertEqual((fake.requests[1]["reasoning_effort"], fake.requests[1]["response_format"]), ("low", {"type": "json_object"}))

    def test_sends_temperature_and_max_tokens_only_when_given(self):
        fake = FakeJudge(["a", "b"])
        self.addCleanup(fake.close)
        client = self._client(fake)
        client.complete("p")
        client.complete("p", temperature=0.7, max_tokens=128)
        self.assertNotIn("temperature", fake.requests[0])
        self.assertNotIn("max_tokens", fake.requests[0])
        self.assertEqual((fake.requests[1]["temperature"], fake.requests[1]["max_tokens"]), (0.7, 128))

    def test_message_text_falls_back_to_reasoning_content(self):
        self.assertEqual(message_text({"content": "hi"}), "hi")
        self.assertEqual(message_text({"content": "", "reasoning_content": "think"}), "think")
        self.assertEqual(message_text({"content": None, "reasoning": "r"}), "r")
        self.assertEqual(message_text({"content": "visible", "reasoning_content": "hidden"}), "visible")
        self.assertEqual(message_text({}), "")


if __name__ == "__main__":
    unittest.main()
