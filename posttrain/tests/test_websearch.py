"""Web search backends: registry, Tavily parsing, cache, licence gate and the client."""

import tempfile
import unittest
from pathlib import Path

from posttrain.websearch import SearchClient, load_backends, load_policy, open_client, resolve_backend
from posttrain.websearch.cache import DiskCache
from posttrain.websearch.client import BACKEND_CLASSES
from posttrain.websearch.licensing import LicensePolicy
from posttrain.websearch.tavily import EXTRACT_BATCH, TavilyBackend
from posttrain.websearch.types import Page

ENV = {"TAVILY_API_KEY": "tk"}


class FakeTavily:
    """A transport that records requests and answers search and extract like Tavily."""

    def __init__(self, unreadable: frozenset[str] = frozenset()):
        self.requests: list[tuple[str, dict, str]] = []
        self.unreadable = unreadable

    def __call__(self, url: str, body: dict, api_key: str) -> dict:
        self.requests.append((url, body, api_key))
        if url.endswith("/search"):
            return {
                "results": [
                    {"url": "https://www.sec.gov/a", "title": "A", "content": "snip", "score": 0.9},
                    {"url": "https://blog.example.com/b", "title": "B", "content": "x", "score": 0.5},
                ],
                "usage": {"credits": 1},
            }
        ok = [u for u in body["urls"] if u not in self.unreadable]
        return {
            "results": [{"url": u, "raw_content": f"# {u}"} for u in ok],
            "failed_results": [{"url": u, "error": "blocked"} for u in body["urls"] if u in self.unreadable],
            "usage": {"credits": len(ok)},
        }


def _client(fake, **kwargs) -> SearchClient:
    return SearchClient(TavilyBackend(resolve_backend("tavily", env=ENV), fake), **kwargs)


class BackendConfigTests(unittest.TestCase):
    def test_key_comes_from_the_backends_variable(self):
        got = resolve_backend("tavily", env=ENV)
        self.assertEqual((got.api_key, got.base_url), ("tk", "https://api.tavily.com"))
        self.assertEqual(got.capabilities, {"search", "extract"})

    def test_explicit_fields_override_the_row(self):
        got = resolve_backend("tavily", base_url="http://x/", api_key="k", env={})
        self.assertEqual((got.base_url, got.api_key), ("http://x", "k"))

    def test_missing_key_names_the_variable(self):
        with self.assertRaisesRegex(ValueError, "TAVILY_API_KEY"):
            resolve_backend("tavily", env={})

    def test_unknown_backend_fails_loud(self):
        with self.assertRaisesRegex(ValueError, "not one of"):
            resolve_backend("nope", api_key="k", env={})

    def test_every_backend_in_the_registry_has_a_class_and_the_reverse(self):
        self.assertEqual(set(load_backends()), set(BACKEND_CLASSES))

    def test_open_client_builds_the_backend_class(self):
        self.assertIsInstance(open_client("tavily", api_key="k").backend, TavilyBackend)


class TavilyTests(unittest.TestCase):
    def test_search_parses_hits_and_sends_the_request(self):
        fake = FakeTavily()
        backend = TavilyBackend(resolve_backend("tavily", env=ENV), fake)
        hits = backend.search("q", max_results=3, domains=["sec.gov"], depth="advanced")
        url, body, key = fake.requests[0]
        self.assertEqual((url, key), ("https://api.tavily.com/search", "tk"))
        self.assertEqual((body["query"], body["max_results"], body["search_depth"], body["include_domains"]), ("q", 3, "advanced", ["sec.gov"]))
        self.assertEqual([(h.url, h.title, h.snippet, h.score, h.backend) for h in hits][0], ("https://www.sec.gov/a", "A", "snip", 0.9, "tavily"))
        self.assertEqual(backend.usage, {"calls": 1, "credits": 1})

    def test_extract_hashes_the_markdown_and_omits_unreadable_urls(self):
        backend = TavilyBackend(resolve_backend("tavily", env=ENV), FakeTavily(unreadable=frozenset({"https://bad"})))
        pages = backend.extract(["https://ok", "https://bad"])
        self.assertEqual([p.url for p in pages], ["https://ok"])
        self.assertEqual(len(pages[0].sha256), 64)
        self.assertFalse(pages[0].allowed)

    def test_extract_batches_to_the_api_limit(self):
        fake = FakeTavily()
        backend = TavilyBackend(resolve_backend("tavily", env=ENV), fake)
        backend.extract([f"https://u{i}" for i in range(EXTRACT_BATCH + 1)])
        self.assertEqual([len(r[1]["urls"]) for r in fake.requests], [EXTRACT_BATCH, 1])

    def test_crawl_is_unsupported(self):
        backend = TavilyBackend(resolve_backend("tavily", env=ENV), FakeTavily())
        with self.assertRaisesRegex(NotImplementedError, "crawl"):
            backend.crawl("https://x")


class LicensePolicyTests(unittest.TestCase):
    def test_subdomain_matches_and_lookalike_does_not(self):
        policy = load_policy()
        self.assertEqual(policy.license_for("https://www.sec.gov/x"), "us-gov-public-domain")
        self.assertIsNone(policy.license_for("https://notsec.gov.evil.com/x"))
        self.assertIsNone(policy.license_for("https://evilsec.gov/x"))

    def test_longest_domain_wins(self):
        policy = load_policy()
        self.assertEqual(policy.license_for("https://nvd.nist.gov/x"), "us-gov-public-domain")
        nested = LicensePolicy({"example.com": "a", "docs.example.com": "b"})
        self.assertEqual(nested.license_for("https://docs.example.com/p"), "b")

    def test_apply_tags_allowed_and_denied_pages(self):
        policy = load_policy()
        page = Page("https://blog.example.com/b", "", "m", "tavily", "t", "h")
        denied = policy.apply(page)
        self.assertEqual((denied.allowed, denied.license, denied.deny_reason), (False, None, "domain is not on the allowlist"))
        allowed = policy.apply(Page("https://sec.gov/a", "", "m", "tavily", "t", "h"))
        self.assertEqual((allowed.allowed, allowed.license, allowed.deny_reason), (True, "us-gov-public-domain", None))


class ClientTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = DiskCache(Path(tmp.name))

    def test_repeated_search_is_served_from_the_cache(self):
        fake = FakeTavily()
        client = _client(fake, cache=self.cache)
        first = client.search("q")
        second = client.search("q")
        self.assertEqual(first, second)
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(client.usage["cache_hits"], 1)

    def test_a_different_request_is_not_a_cache_hit(self):
        fake = FakeTavily()
        client = _client(fake, cache=self.cache)
        client.search("q", max_results=3)
        client.search("q", max_results=4)
        self.assertEqual(len(fake.requests), 2)

    def test_extract_fetches_only_uncached_urls_and_keeps_order(self):
        fake = FakeTavily()
        client = _client(fake, cache=self.cache)
        client.extract(["https://sec.gov/a"])
        pages = client.extract(["https://sec.gov/b", "https://sec.gov/a"])
        self.assertEqual(fake.requests[1][1]["urls"], ["https://sec.gov/b"])
        self.assertEqual([p.url for p in pages], ["https://sec.gov/b", "https://sec.gov/a"])
        self.assertTrue(all(p.allowed for p in pages))

    def test_cached_pages_take_the_current_policy(self):
        fake = FakeTavily()
        _client(fake, cache=self.cache).extract(["https://blog.example.com/b"])
        widened = _client(fake, cache=self.cache, policy=LicensePolicy({"example.com": "cc0"}))
        page = widened.extract(["https://blog.example.com/b"])[0]
        self.assertEqual((page.allowed, page.license, len(fake.requests)), (True, "cc0", 1))

    def test_search_pages_extracts_only_allowed_hits(self):
        fake = FakeTavily()
        pages = _client(fake).search_pages("q")
        self.assertEqual([p.url for p in pages], ["https://www.sec.gov/a"])
        self.assertEqual(fake.requests[1][1]["urls"], ["https://www.sec.gov/a"])

    def test_offline_miss_raises_and_a_hit_needs_no_network(self):
        fake = FakeTavily()
        _client(fake, cache=self.cache).search("q")
        offline = _client(FakeTavily(), cache=self.cache, offline=True)
        self.assertEqual(len(offline.search("q")), 2)
        with self.assertRaisesRegex(LookupError, "offline cache miss"):
            offline.search("other")
        self.assertEqual(offline.backend._post.requests, [])

    def test_offline_without_a_cache_is_refused(self):
        with self.assertRaisesRegex(ValueError, "offline needs a cache"):
            _client(FakeTavily(), offline=True)


if __name__ == "__main__":
    unittest.main()
