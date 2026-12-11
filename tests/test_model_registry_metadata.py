"""Deterministic registry metadata/cache tests; no credentials or network calls."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import os
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from one_especial_proxy.models_registry import FAILED_REFRESH_BACKOFF, RemoteModelRegistry
from one_especial_proxy.upstream import UpstreamError


class _ObservedLock:
    """Expose when all workers have attempted the registry's single lock."""

    def __init__(self, workers):
        self._lock = threading.Lock()
        self._counter_lock = threading.Lock()
        self._attempts = 0
        self._workers = workers
        self.all_attempting = threading.Event()

    def __enter__(self):
        with self._counter_lock:
            self._attempts += 1
            if self._attempts == self._workers:
                self.all_attempting.set()
        self._lock.acquire()
        return self

    def __exit__(self, *args):
        self._lock.release()

    def locked(self):
        return self._lock.locked()


class TestModelRegistryMetadata(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        clock = mock.patch(
            "one_especial_proxy.models_registry.time.monotonic",
            side_effect=lambda: self.now,
        )
        clock.start()
        self.addCleanup(clock.stop)
        fetch = mock.patch("one_especial_proxy.models_registry.upstream.fetch_models")
        self.fetch = fetch.start()
        self.addCleanup(fetch.stop)
        self.fetch.return_value = [{"slug": "model-a", "display_name": "Model A"}]
        self.registry = RemoteModelRegistry("https://example.invalid/v1", ttl=60)

    def test_live_metadata_is_normalized_and_allowlisted(self):
        self.fetch.return_value = [{
            "slug": "model-a",
            "display_name": "Model A",
            "description": "Public model description",
            "context_window": 272000,
            "max_context_window": 872000,
            "supported_reasoning_levels": [
                {"effort": "low", "description": "Less reasoning"},
                {"effort": "medium"}, {"effort": "high"},
                {"effort": "max"}, {"effort": "ultra"},
            ],
            "default_reasoning_level": "medium",
            "input_modalities": ["text", "image"],
            "supports_parallel_tool_calls": True,
            "supports_reasoning_summaries": True,
            "supports_reasoning_summary_parameter": False,
            "supports_search_tool": False,
            "supported_in_api": True,
            "base_instructions": "Do not expose instructions",
            "model_messages": [{"role": "system", "content": "Do not expose"}],
            "visibility": "list",
            "unknown_metadata": {"private": "Do not expose"},
        }]
        expected = {
            "id": "model-a",
            "display_name": "Model A",
            "description": "Public model description",
            "context_window": 272000,
            "max_context_window": 872000,
            "supported_reasoning_levels": ["low", "medium", "high", "max", "ultra"],
            "default_reasoning_level": "medium",
            "input_modalities": ["text", "image"],
            "supports_parallel_tool_calls": True,
            "supports_reasoning_summaries": True,
            "supports_reasoning_summary_parameter": False,
            "supports_search_tool": False,
            "supported_in_api": True,
        }
        self.assertEqual(self.registry.get("token-a"), [expected])
        self.assertEqual(self.registry.metadata("model-a"), expected)
        self.assertNotIn("max_output_tokens", expected)

    def test_context_ceiling_is_never_promoted_to_active_context_or_output(self):
        self.fetch.return_value = [{"slug": "model-a", "max_context_window": 872000}]
        self.assertEqual(self.registry.get("token-a"), [{
            "id": "model-a", "display_name": "model-a", "max_context_window": 872000,
        }])

    def test_explicit_output_limit_is_retained_without_guessing(self):
        self.fetch.return_value = [{
            "slug": "model-a", "context_window": 500000, "max_output_tokens": 16000,
        }]
        row = self.registry.get("token-a")[0]
        self.assertEqual(row["context_window"], 500000)
        self.assertEqual(row["max_output_tokens"], 16000)
        self.assertNotIn("max_context_window", row)

    def test_invalid_numeric_values_are_not_coerced(self):
        for value in (0, -1, True, False, "272000", 272000.0, float("inf"), None, {}):
            with self.subTest(value=value):
                self.fetch.return_value = [{
                    "slug": "model-a", "context_window": value,
                    "max_context_window": value, "max_output_tokens": value,
                }]
                self.assertEqual(self.registry.get("token-a", force=True), [{
                    "id": "model-a", "display_name": "model-a",
                }])

    def test_invalid_capability_values_do_not_become_truthy_flags(self):
        self.fetch.return_value = [{
            "slug": "model-a", "description": {"private": "not a description"},
            "supports_parallel_tool_calls": "false", "supports_reasoning_summaries": 1,
            "supports_reasoning_summary_parameter": None, "supports_search_tool": [],
            "supported_in_api": "true", "supported_reasoning_levels": "high",
            "input_modalities": {"image": True}, "default_reasoning_level": False,
        }]
        self.assertEqual(self.registry.get("token-a"), [{
            "id": "model-a", "display_name": "model-a",
        }])

    def test_capability_lists_drop_invalid_entries_and_preserve_new_efforts(self):
        self.fetch.return_value = [{
            "slug": "model-a",
            "supported_reasoning_levels": [
                {"effort": " LOW ", "base_instructions": "private"},
                {"effort": "ultra"}, {"effort": "low"}, "MAX", {}, None, 1,
                {"effort": ["high"]}, "",
            ],
            "default_reasoning_level": " ULTRA ",
            "input_modalities": [" TEXT ", "image", "text", {}, None, ""],
        }]
        row = self.registry.get("token-a")[0]
        self.assertEqual(row["supported_reasoning_levels"], ["low", "ultra", "max"])
        self.assertEqual(row["default_reasoning_level"], "ultra")
        self.assertEqual(row["input_modalities"], ["text", "image"])

    def test_legacy_rows_and_id_fallback_remain_compatible(self):
        self.fetch.return_value = [
            {"slug": "model-a", "display_name": "Model A"},
            {"id": "model-b"}, {"slug": "", "id": "model-c", "display_name": None},
            {}, {"slug": " "}, {"slug": 17}, None, "not a model",
        ]
        self.assertEqual(self.registry.get("token-a"), [
            {"id": "model-a", "display_name": "Model A"},
            {"id": "model-b", "display_name": "model-b"},
            {"id": "model-c", "display_name": "model-c"},
        ])
        self.assertEqual(self.registry.slugs(), {"model-a", "model-b", "model-c"})

    def test_mutating_inputs_or_returned_values_does_not_change_cache(self):
        raw = [{
            "slug": "model-a", "display_name": "Model A", "context_window": 272000,
            "input_modalities": ["text", "image"],
            "supported_reasoning_levels": [{"effort": "low"}, {"effort": "ultra"}],
        }]
        self.fetch.return_value = raw
        first = self.registry.get("token-a")
        expected = deepcopy(first)
        raw[0]["slug"] = "mutated-input"
        raw[0]["input_modalities"].append("audio")
        raw[0]["supported_reasoning_levels"][0]["effort"] = "mutated-input"
        first[0]["id"] = "mutated-result"
        first[0]["input_modalities"].clear()
        first[0]["supported_reasoning_levels"].append("mutated-result")
        first.append({"id": "injected"})
        cached = self.registry.metadata("model-a")
        self.assertEqual(cached, expected[0])
        cached["supported_reasoning_levels"].clear()
        cached["input_modalities"].append("mutated-metadata")
        slugs = self.registry.slugs()
        slugs.clear()
        self.assertEqual(self.registry.get("token-a"), expected)
        self.assertEqual(self.registry.metadata("model-a"), expected[0])
        self.assertEqual(self.registry.slugs(), {"model-a"})
        self.fetch.assert_called_once()

    def test_metadata_accessor_never_fetches_even_when_expired(self):
        self.assertIsNone(self.registry.metadata("model-a"))
        self.assertEqual(self.registry.slugs(), set())
        self.fetch.assert_not_called()
        row = self.registry.get("token-a")[0]
        self.now = 10000
        self.assertEqual(self.registry.metadata("model-a"), row)
        self.assertIsNone(self.registry.metadata("missing-model"))
        self.fetch.assert_called_once()

    def test_ttl_refreshes_at_boundary_and_caches_empty_catalogs(self):
        self.registry.get("token-a")  # monotonic zero is a valid fetch timestamp
        self.now = 59
        self.registry.get("token-a")
        self.fetch.assert_called_once()
        self.now = 60
        self.fetch.return_value = []
        self.assertEqual(self.registry.get("token-a"), [])
        self.assertIsNone(self.registry.metadata("model-a"))
        self.assertEqual(self.registry.slugs(), set())
        self.now = 119
        self.assertEqual(self.registry.get("token-a"), [])
        self.assertEqual(self.fetch.call_count, 2)
        self.now = 120
        self.fetch.return_value = [{"slug": "model-b", "context_window": 500000}]
        self.assertEqual(self.registry.get("token-a")[0]["context_window"], 500000)
        self.assertEqual(self.fetch.call_count, 3)

    def test_failed_refresh_preserves_same_token_cache_and_backs_off(self):
        expected = self.registry.get("token-a")
        self.now = 60
        self.fetch.side_effect = UpstreamError(503, "catalog unavailable", "details")
        self.assertEqual(self.registry.get("token-a"), expected)
        self.assertIn("catalog unavailable", self.registry.last_error)
        self.now = 60 + FAILED_REFRESH_BACKOFF - 1
        self.assertEqual(self.registry.get("token-a"), expected)
        self.assertEqual(self.registry.metadata("model-a"), expected[0])
        self.assertEqual(self.fetch.call_count, 2)
        self.now = 60 + FAILED_REFRESH_BACKOFF
        self.fetch.side_effect = None
        self.fetch.return_value = [{"slug": "model-b"}]
        self.assertEqual(self.registry.get("token-a")[0]["id"], "model-b")
        self.assertEqual(self.registry.last_error, "")
        self.assertEqual(self.fetch.call_count, 3)

    def test_initial_failure_also_backs_off_with_an_empty_cache(self):
        self.fetch.side_effect = UpstreamError(503, "offline")
        self.assertEqual(self.registry.get("token-a"), [])
        self.now = FAILED_REFRESH_BACKOFF - 1
        self.assertEqual(self.registry.get("token-a"), [])
        self.fetch.assert_called_once()
        self.now = FAILED_REFRESH_BACKOFF
        self.registry.get("token-a")
        self.assertEqual(self.fetch.call_count, 2)

    def test_force_bypasses_fresh_ttl_and_failed_refresh_backoff(self):
        self.registry.get("token-a")
        self.fetch.side_effect = UpstreamError(503, "offline")
        self.registry.get("token-a", force=True)
        self.assertEqual(self.fetch.call_count, 2)
        self.fetch.side_effect = None
        self.fetch.return_value = [{"slug": "model-b"}]
        self.assertEqual(self.registry.get("token-a", force=True)[0]["id"], "model-b")
        self.assertEqual(self.registry.last_error, "")
        self.assertEqual(self.fetch.call_count, 3)

    def test_token_switch_fetches_immediately_and_retains_only_digest(self):
        self.registry.get("token-a")
        self.fetch.return_value = [{"slug": "model-b"}]
        self.assertEqual(self.registry.get("token-b")[0]["id"], "model-b")
        self.assertIsNone(self.registry.metadata("model-a"))
        self.assertEqual(self.registry.slugs(), {"model-b"})
        self.assertEqual(self.fetch.call_count, 2)
        self.fetch.assert_called_with("https://example.invalid/v1", "token-b")
        self.assertEqual(self.registry._token_digest, hashlib.sha256(b"token-b").digest())
        self.assertNotIn("token-a", vars(self.registry).values())
        self.assertNotIn("token-b", vars(self.registry).values())

    def test_failed_token_switch_never_returns_previous_account_rows(self):
        self.registry.get("token-a")
        self.fetch.side_effect = UpstreamError(403, "different account unavailable")
        self.assertEqual(self.registry.get("token-b"), [])
        self.assertEqual(self.registry.slugs(), set())
        self.assertIsNone(self.registry.metadata("model-a"))
        self.assertEqual(self.registry.get("token-b"), [])
        self.assertEqual(self.fetch.call_count, 2)
        # Switching back must fetch too, rather than reviving token-a's old rows.
        self.assertEqual(self.registry.get("token-a"), [])
        self.assertEqual(self.fetch.call_count, 3)
        self.assertEqual(self.registry.slugs(), set())

    def test_token_switch_resets_previous_tokens_failure_backoff(self):
        self.fetch.side_effect = UpstreamError(503, "offline")
        self.registry.get("token-a")
        self.fetch.side_effect = None
        self.fetch.return_value = [{"slug": "model-b"}]
        self.assertEqual(self.registry.get("token-b")[0]["id"], "model-b")
        self.assertEqual(self.registry.last_error, "")
        self.assertEqual(self.fetch.call_count, 2)

    def test_malformed_json_or_catalog_preserves_cache_and_backs_off(self):
        for failure in (ValueError("invalid JSON"), {"models": []}):
            with self.subTest(failure=failure):
                registry = RemoteModelRegistry(ttl=0)
                self.fetch.side_effect = None
                self.fetch.return_value = [{"slug": "model-a"}]
                expected = registry.get("token-a")
                if isinstance(failure, Exception):
                    self.fetch.side_effect = failure
                else:
                    self.fetch.return_value = failure
                self.assertEqual(registry.get("token-a"), expected)
                self.assertTrue(registry.last_error)
                attempts = self.fetch.call_count
                self.assertEqual(registry.get("token-a"), expected)
                self.assertEqual(self.fetch.call_count, attempts)

    def _concurrent_reads(self, *, failure=False):
        workers = 8
        observed_lock = _ObservedLock(workers)
        self.registry._lock = observed_lock
        fetch_started = threading.Event()
        release_fetch = threading.Event()

        def fetch(base_url, token):
            self.assertTrue(observed_lock.locked(), "fetch must hold the registry lock")
            fetch_started.set()
            if not release_fetch.wait(5):
                raise AssertionError("test did not release the blocked fetch")
            if failure:
                raise UpstreamError(503, "offline")
            return [{"slug": "model-b"}]

        self.fetch.reset_mock()
        self.fetch.side_effect = fetch
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.registry.get, "token-a") for _ in range(workers)]
            try:
                self.assertTrue(fetch_started.wait(5))
                self.assertTrue(observed_lock.all_attempting.wait(5))
                self.assertEqual(self.fetch.call_count, 1)
            finally:
                release_fetch.set()
            return [future.result(timeout=5) for future in futures]

    def test_concurrent_expired_reads_share_one_refresh(self):
        self.registry.get("token-a")
        self.now = 60
        rows = self._concurrent_reads()
        self.assertEqual(rows, [[{"id": "model-b", "display_name": "model-b"}]] * 8)
        self.fetch.assert_called_once()
        rows[0][0]["id"] = "mutated"
        self.assertEqual(rows[1][0]["id"], "model-b")
        self.assertEqual(self.registry.slugs(), {"model-b"})

    def test_concurrent_failed_reads_share_one_attempt_and_stale_rows(self):
        expected = self.registry.get("token-a")
        self.now = 60
        self.assertEqual(self._concurrent_reads(failure=True), [expected] * 8)
        self.assertEqual(self.registry.get("token-a"), expected)
        self.fetch.assert_called_once()
        self.assertIn("offline", self.registry.last_error)


if __name__ == "__main__":
    unittest.main()
