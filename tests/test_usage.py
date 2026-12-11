"""Tests for ChatGPT usage response normalization."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from claude_gpt_gateway.upstream import UpstreamError, _normalize_usage


class TestNormalizeUsage(unittest.TestCase):
    def test_normalizes_available_windows(self):
        report = _normalize_usage({
            "plan_type": "plus",
            "rate_limit": {
                "limit_reached": False,
                "primary_window": {
                    "used_percent": 42,
                    "limit_window_seconds": 18000,
                    "reset_at": 1234567890,
                },
                "secondary_window": {
                    "used_percent": 68,
                    "limit_window_seconds": 604800,
                    "reset_at": 1234567890,
                },
            },
            "email": "not-returned@example.com",
        })

        self.assertEqual(report["plan_type"], "plus")
        self.assertFalse(report["limit_reached"])
        self.assertEqual(report["primary_window"]["used_percent"], 42)
        self.assertEqual(report["secondary_window"]["limit_window_seconds"], 604800)
        self.assertNotIn("email", report)

    def test_rejects_missing_usage_windows(self):
        with self.assertRaises(UpstreamError):
            _normalize_usage({"rate_limit": {"primary_window": {"used_percent": "unknown"}}})


if __name__ == "__main__":
    unittest.main(verbosity=2)
