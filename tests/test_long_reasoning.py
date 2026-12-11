"""Long-reasoning policy stays opt-in and respects model capabilities."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from claude_gpt_gateway.config import Config
from claude_gpt_gateway.translate_request import RequestTranslator


class TestLongReasoning(unittest.TestCase):
    def translate(self, extra=None, **kwargs):
        payload = {"messages": [], "max_tokens": 24000,
                   "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}
        payload.update(extra or {})
        return RequestTranslator().translate(payload, "gpt-new", "", **kwargs)

    def test_live_catalog_keeps_max_for_new_models(self):
        body = self.translate(model_info={"supported_reasoning_levels": ["low", "high", "xhigh", "max", "ultra"]})
        self.assertEqual(body["reasoning"]["effort"], "max")

    def test_deep_reasoning_budget_is_opt_in(self):
        self.assertEqual(self.translate()["max_output_tokens"], 24000)
        body = self.translate(reasoning_output_tokens=128000)
        self.assertEqual(body["max_output_tokens"], 128000)

    def test_deep_reasoning_budget_respects_model_ceiling(self):
        body = self.translate(reasoning_output_tokens=128000,
                              model_info={"max_output_tokens": 64000})
        self.assertEqual(body["max_output_tokens"], 64000)
        body = self.translate(reasoning_output_tokens=128000, max_output_limit=96000,
                              model_info={"max_output_tokens": 64000})
        self.assertEqual(body["max_output_tokens"], 64000)

    def test_configured_ceiling_limits_client_and_promoted_budget(self):
        body = self.translate({"max_tokens": 500000}, reasoning_output_tokens=128000,
                              max_output_limit=128000)
        self.assertEqual(body["max_output_tokens"], 128000)

    def test_low_and_medium_effort_are_not_promoted(self):
        for effort in ("low", "medium"):
            body = self.translate({"max_tokens": 1024, "output_config": {"effort": effort}},
                                  reasoning_output_tokens=128000)
            self.assertEqual(body["max_output_tokens"], 1024)

    def test_helpers_without_explicit_reasoning_keep_small_output(self):
        body = self.translate({"max_tokens": 1024, "thinking": None, "output_config": {}},
                              default_effort="xhigh", reasoning_output_tokens=128000)
        self.assertEqual(body["max_output_tokens"], 1024)
        self.assertEqual(body["reasoning"]["effort"], "medium")

    def test_disabled_reasoning_is_not_promoted(self):
        body = self.translate({"max_tokens": 1024, "thinking": {"type": "disabled"}},
                              model_info={"supported_reasoning_levels": ["none", "low", "high"]},
                              reasoning_output_tokens=128000)
        self.assertEqual(body["max_output_tokens"], 1024)
        self.assertEqual(body["reasoning"], {"effort": "none"})

    def test_live_effort_subset_is_validated(self):
        body = self.translate(model_info={"supported_reasoning_levels": ["low", "medium", "high"]})
        self.assertEqual(body["reasoning"]["effort"], "high")

    def test_models_can_opt_out_of_summary_parameter(self):
        body = self.translate(model_info={"supports_reasoning_summary_parameter": False})
        self.assertNotIn("summary", body["reasoning"])

    def test_default_effort_does_not_override_explicit_selection(self):
        for effort in ("low", "medium", "high", "xhigh", "max"):
            body = self.translate({"output_config": {"effort": effort}}, default_effort="high",
                                  model_info={"supported_reasoning_levels": ["low", "medium", "high", "xhigh", "max"]})
            self.assertEqual(body["reasoning"]["effort"], effort)

    def test_default_effort_is_used_for_adaptive_thinking(self):
        body = self.translate({"output_config": {}}, default_effort="high")
        self.assertEqual(body["reasoning"]["effort"], "high")

    def test_mid_conversation_system_messages_keep_operator_role(self):
        body = self.translate({"messages": [
            {"role": "user", "content": "question"},
            {"role": "system", "content": "new operator instruction"},
        ]})
        self.assertEqual([item["role"] for item in body["input"]], ["user", "developer"])
        self.assertEqual(body["input"][1]["content"][0]["type"], "input_text")

    def test_tool_error_marker_and_strict_schema_are_preserved(self):
        body = self.translate({
            "tools": [{"name": "tool", "strict": True, "input_schema": {
                "type": "object", "properties": {}, "additionalProperties": False}}],
            "messages": [{"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": "c", "is_error": True, "content": "permission denied",
            }]}],
        })
        self.assertTrue(body["tools"][0]["strict"])
        self.assertIn("is_error=true", body["input"][0]["output"])
        self.assertIn("permission denied", body["input"][0]["output"])

    def test_parallel_calls_follow_live_capabilities(self):
        body = self.translate(model_info={"supports_parallel_tool_calls": False})
        self.assertFalse(body["parallel_tool_calls"])

    def test_config_rejects_invalid_policy(self):
        for kwargs in ({"reasoning_output_tokens": -1}, {"reasoning_output_tokens": True},
                       {"model_max_output_tokens": "unlimited"}, {"default_reasoning_effort": "ultra"},
                       {"timeout_seconds": 0}, {"models_cache_ttl_seconds": -5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs).validate_listener()


if __name__ == "__main__":
    unittest.main(verbosity=2)
