"""A refreshed GPT-only picker must not duplicate family rows or lose settings."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from one_especial_proxy.__main__ import main
from one_especial_proxy.client_settings import apply_client_settings, merge_settings, settings_fragment
from one_especial_proxy.config import Config
from one_especial_proxy.model_picker import fetch_picker_catalog, merge_picker, picker_rows, sync_picker

CATALOG = [
    {"id": "gpt-6.1-sol", "display_name": "GPT-6.1 Sol", "source": "siwc", "max_input_tokens": 500000},
    {"id": "anthropic/gpt-6.1-sol", "upstream_model": "gpt-6.1-sol", "display_name": "GPT-6.1 Sol", "source": "siwc"},
    {"id": "gpt-6.2-astra", "display_name": "GPT-6.2 Astra", "source": "siwc", "max_input_tokens": 272000},
]


class TestPicker(unittest.TestCase):
    def config(self, **kwargs):
        return Config(sync_model_picker=True, default_model="gpt-6.1-sol", client_context_tokens=500000, **kwargs)

    def test_aliases_deduplicate_and_default_model_is_first(self):
        rows = picker_rows(CATALOG, self.config())
        self.assertEqual([r["model"] for r in rows], ["gpt-6.1-sol", "gpt-6.2-astra"])
        self.assertEqual(rows[0]["label"], "GPT-6.1 Sol")
        self.assertIn("500,000", rows[0]["description"])
        self.assertNotIn("behavesAs", rows[0])

    def test_invalid_or_claude_branded_rows_do_not_enter_picker(self):
        rows = picker_rows([None, {"id": ""}, {"id": "claude-opus-5-5"},
                            {"id": "bad\nname"}, {"id": "hidden", "supported_in_api": False},
                            *CATALOG], self.config())
        self.assertEqual(len(rows), 2)
        with self.assertRaises(ValueError):
            picker_rows([], self.config())

    def test_refresh_replaces_only_owned_rows_and_keeps_user_favorites_once(self):
        existing = {"env": {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "500000"}, "modelPicker": {
            "replaceBuiltInOptions": False, "options": [
                {"model": "gone", "description": "[gateway] old"},
                {"model": "gpt-6.1-sol", "description": "Основная модель через собственный шлюз."},
                {"model": "gpt-6.2-astra", "label": "My favorite"},
                {"model": "my-custom", "label": "Keep"},
            ]}, "permissions": {"deny": ["Bash(no)"]}, "enabledPlugins": {"keep": True}}
        original = copy.deepcopy(existing)
        result = merge_picker(existing, CATALOG, self.config())
        self.assertEqual(existing, original)
        self.assertEqual(result["env"], existing["env"])
        self.assertEqual(result["permissions"], existing["permissions"])
        self.assertTrue(result["enabledPlugins"]["keep"])
        rows = result["modelPicker"]["options"]
        self.assertEqual([r["model"] for r in rows], ["gpt-6.1-sol", "gpt-6.2-astra", "my-custom"])
        self.assertEqual(rows[1]["label"], "My favorite")
        self.assertTrue(result["modelPicker"]["replaceBuiltInOptions"])

    def test_empty_catalog_never_erases_previous_list(self):
        previous = {"modelPicker": {"options": [{"model": "old"}]}}
        before = copy.deepcopy(previous)
        with self.assertRaises(ValueError):
            merge_picker(previous, [], self.config())
        self.assertEqual(previous, before)

    def test_only_synced_mode_hides_builtins_and_disables_phantom_1m(self):
        patch = settings_fragment(self.config())
        self.assertTrue(patch["modelPicker"]["replaceBuiltInOptions"])
        self.assertEqual(patch["env"]["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"], "0")
        self.assertEqual(patch["env"]["CLAUDE_CODE_DISABLE_1M_CONTEXT"], "1")
        self.assertEqual(patch["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "500000")
        self.assertNotIn("CLAUDE_CODE_DISABLE_1M_CONTEXT", settings_fragment(Config())["env"])

    def test_hook_install_is_idempotent_and_preserves_other_hooks(self):
        other = {"matcher": "startup|resume", "hooks": [{"type": "command", "command": "user-hook"}]}
        existing = {"hooks": {"SessionStart": [other], "Stop": [{"hooks": [{"type": "command", "command": "stop"}]}]}}
        cfg = self.config()
        once = merge_settings(existing, cfg, "/tmp/picker-settings.json")
        twice = merge_settings(once, cfg, "/tmp/picker-settings.json")
        self.assertEqual(once, twice)
        self.assertEqual(once["hooks"]["SessionStart"][0], other)
        self.assertEqual(once["hooks"]["Stop"], existing["hooks"]["Stop"])
        hook = once["hooks"]["SessionStart"][1]["hooks"][0]
        self.assertIn("sync-models", hook["args"])
        self.assertIn(str(Path("/tmp/picker-settings.json").resolve()), hook["args"])
        disabled = merge_settings(once, Config(), "/tmp/picker-settings.json")
        self.assertEqual(disabled["hooks"]["SessionStart"], [other])

    def test_apply_fetches_catalog_before_publishing_and_preserves_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text('{"model":"gpt-6-astra","enabledPlugins":{"keep":true}}')
            with mock.patch("one_especial_proxy.client_settings.fetch_picker_catalog", return_value=CATALOG):
                apply_client_settings(self.config(), str(path))
            result = json.loads(path.read_text())
            self.assertEqual(result["model"], "gpt-6-astra")
            self.assertEqual(result["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "500000")
            self.assertEqual(len(result["modelPicker"]["options"]), 2)
            self.assertTrue(result["enabledPlugins"]["keep"])
            self.assertEqual(len(result["hooks"]["SessionStart"]), 1)

    def test_sync_no_change_does_not_rewrite_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text('{}')
            with mock.patch("one_especial_proxy.model_picker.fetch_picker_catalog", return_value=CATALOG):
                self.assertTrue(sync_picker(self.config(), str(path))[2])
                with mock.patch("one_especial_proxy.model_picker._atomic_write_json") as write:
                    self.assertFalse(sync_picker(self.config(), str(path))[2])
                    write.assert_not_called()

    def test_failed_hook_is_nonblocking_and_preserves_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text(json.dumps({"auth_dir": str(Path(tmp)/"auth"), "sync_model_picker": True}))
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"keep":true}')
            out = io.StringIO()
            with mock.patch("one_especial_proxy.model_picker.fetch_picker_catalog", side_effect=ValueError("offline")), contextlib.redirect_stdout(out):
                self.assertEqual(main(["sync-models", "--hook", "--config", str(cfg), "--settings-path", str(settings)]), 0)
            self.assertTrue(json.loads(out.getvalue())["suppressOutput"])
            self.assertEqual(settings.read_text(), '{"keep":true}')

    def test_metadata_reader_rejects_nonloopback_before_network(self):
        with mock.patch("urllib.request.build_opener") as opener:
            with self.assertRaises(ValueError):
                fetch_picker_catalog(self.config(host="example.com", api_keys=["secret"]))
            opener.assert_not_called()

    def test_installed_hook_command_executes_with_sessionstart_input(self):
        class Backend(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                assert self.path == "/v1/models?limit=1000"
                assert self.headers.get("x-api-key") == "local-test"
                body = json.dumps({"data": CATALOG}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                config_path = Path(tmp) / "config.json"
                config_path.write_text(json.dumps({"auth_dir": str(Path(tmp)/"auth"), "sync_model_picker": True,
                                                   "api_keys": ["local-test"], "port": server.server_port}))
                target = Path(tmp) / "settings.json"
                target.write_text('{"keep":true}')
                config = self.config(port=server.server_port, api_keys=["local-test"], path=str(config_path))
                hook = settings_fragment(config, str(target))["hooks"]["SessionStart"][0]["hooks"][0]
                run = subprocess.run([hook["command"], *hook["args"]], input='{"hook_event_name":"SessionStart","source":"startup"}',
                                     text=True, capture_output=True, timeout=15, cwd=tmp)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertTrue(json.loads(run.stdout)["suppressOutput"])
                result = json.loads(target.read_text())
                self.assertTrue(result["keep"])
                self.assertEqual(len(result["modelPicker"]["options"]), 2)
                self.assertTrue(result["modelPicker"]["replaceBuiltInOptions"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
