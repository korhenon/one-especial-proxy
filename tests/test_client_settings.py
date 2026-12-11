"""Explicit client config merging and readable per-model context commands."""
import contextlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from claude_gpt_gateway.__main__ import main
from claude_gpt_gateway.auth import Credential
from claude_gpt_gateway.client_settings import apply_client_settings, merge_settings, settings_fragment
from claude_gpt_gateway.config import Config


class TestClientSettings(unittest.TestCase):
    def config(self, **extra):
        return Config(claude_code_discovery=True, reasoning_output_tokens=128000,
                      model_max_output_tokens=128000, timeout_seconds=1800,
                      default_reasoning_effort="xhigh", **extra)

    def test_context_is_an_operator_configurable_property(self):
        for window in (100000, 272000, 500000, 1000000):
            fragment = settings_fragment(self.config(client_context_tokens=window))
            self.assertEqual(fragment["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], str(window))
            self.assertEqual(fragment["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "128000")
            self.assertEqual(fragment["env"]["CLAUDE_STREAM_IDLE_TIMEOUT_MS"], "1800000")
        for invalid in (0, True, 99999, "500000", 10000001):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                settings_fragment(self.config(client_context_tokens=invalid))

    def test_merge_preserves_preferences_permissions_and_custom_picker_rows(self):
        original = {
            "model": "gpt-6-astra", "enabledPlugins": {"example": True},
            "permissions": {"deny": ["Bash(dangerous)"]}, "env": {"KEEP": "value"},
            "modelPicker": {"replaceBuiltInOptions": True, "options": [
                {"model": "gpt-6.1-sol", "description": "Основная модель через собственный шлюз."},
                {"model": "gpt-6-astra", "description": "My own custom favorite"},
                {"model": "other", "label": "Keep me"},
            ]},
        }
        before = json.dumps(original, sort_keys=True)
        result = merge_settings(original, self.config())
        self.assertEqual(json.dumps(original, sort_keys=True), before)
        for key in ("model", "enabledPlugins", "permissions"):
            self.assertEqual(result[key], original[key])
        self.assertEqual(result["env"]["KEEP"], "value")
        self.assertFalse(result["modelPicker"]["replaceBuiltInOptions"])
        self.assertEqual([r["model"] for r in result["modelPicker"]["options"]], ["gpt-6-astra", "other"])

    def test_invalid_existing_settings_are_not_silently_replaced(self):
        for existing in ([], {"env": []}, {"modelPicker": {"options": "bad"}}):
            with self.subTest(existing=existing), self.assertRaises(ValueError):
                merge_settings(existing, self.config())

    def test_explicit_apply_is_private_atomic_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text('{"enabledPlugins":{"keep":true}}')
            cfg = self.config(client_context_tokens=500000)
            self.assertEqual(apply_client_settings(cfg, str(path)), path)
            first = json.loads(path.read_text())
            apply_client_settings(cfg, str(path))
            self.assertEqual(first, json.loads(path.read_text()))
            self.assertEqual(first["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "500000")
            self.assertTrue(first["enabledPlugins"]["keep"])
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_apply_requires_existing_regular_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            with self.assertRaises(ValueError):
                apply_client_settings(self.config(), str(missing))
            self.assertFalse(missing.exists())
            target = Path(tmp) / "target.json"
            target.write_text('{}')
            link = Path(tmp) / "link.json"
            link.symlink_to(target)
            with self.assertRaises(ValueError):
                apply_client_settings(self.config(), str(link))
            self.assertEqual(target.read_text(), '{}')

    def test_discovery_can_be_explicitly_disabled_again(self):
        result = merge_settings({"env": {"CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "1"}}, Config())
        self.assertEqual(result["env"]["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"], "0")


class TestContextCommands(unittest.TestCase):
    def make_config(self, tmp):
        path = Path(tmp) / "config.json"
        path.write_text(json.dumps({"auth_dir": str(Path(tmp) / "auth"),
                                    "claude_code_discovery": True, "client_context_tokens": 500000}))
        return str(path)

    def test_contexts_table_and_json_use_actual_active_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_config(tmp)
            registry = mock.Mock()
            registry.last_error = ""
            registry.get.return_value = [{
                "id": "gpt-example", "display_name": "Example GPT", "context_window": 500000,
                "max_context_window": 872000, "supported_reasoning_levels": ["low", "max"],
            }]
            with mock.patch("claude_gpt_gateway.__main__.CredentialStore") as store, \
                 mock.patch("claude_gpt_gateway.__main__.RemoteModelRegistry", return_value=registry):
                store.return_value.get_valid_access_token.return_value = ("fake", Credential(type="siwc"))
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main(["contexts", "--config", path]), 0)
                self.assertIn("ACTIVE CONTEXT", out.getvalue())
                self.assertIn("MAX (NOT ACTIVE)", out.getvalue())
                self.assertIn("client_context_tokens = 500000", out.getvalue())
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main(["contexts", "--config", path, "--json"]), 0)
                row = json.loads(out.getvalue())[0]
                self.assertEqual(row["context_window"], 500000)
                self.assertEqual(row["max_context_window"], 872000)

    def test_clientconfig_print_only_does_not_touch_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_config(tmp)
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"keep":true}')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["clientconfig", "--config", path, "--settings-path", str(settings)]), 0)
            self.assertEqual(settings.read_text(), '{"keep":true}')
            self.assertEqual(json.loads(out.getvalue())["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "500000")

    def test_clientconfig_apply_targets_only_requested_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_config(tmp)
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"keep":true}')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["clientconfig", "--config", path, "--apply", "--settings-path", str(settings)]), 0)
            result = json.loads(settings.read_text())
            self.assertTrue(result["keep"])
            self.assertEqual(result["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "500000")


if __name__ == "__main__":
    unittest.main(verbosity=2)
