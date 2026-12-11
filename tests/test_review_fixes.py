"""Regression tests for bugs found and fixed during the code review."""

import contextlib
import http.client
import io
import json
import os
import platform
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from claude_gpt_gateway import __main__ as cli_module
from claude_gpt_gateway import auth as auth_module
from claude_gpt_gateway import config as config_module
from claude_gpt_gateway import server as server_module
from claude_gpt_gateway import upstream as upstream_module
from claude_gpt_gateway.translate_request import RequestTranslator, normalize_schema
from claude_gpt_gateway.translate_response import StreamTranslator, map_usage


class TestConfigValidationAndPaths(unittest.TestCase):
    def test_relative_auth_and_log_paths_resolve_relative_to_config_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = os.path.join(tmp, "nested")
            os.makedirs(cfg_dir)
            cfg_path = os.path.join(cfg_dir, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump({"auth_dir": "auth", "log_file": "logs/gateway.log"}, fh)
            cfg = config_module.load(cfg_path)
            self.assertEqual(cfg.auth_dir, os.path.join(cfg_dir, "auth"))
            self.assertEqual(cfg.log_file, os.path.join(cfg_dir, "logs", "gateway.log"))
            self.assertTrue(os.path.isdir(cfg.auth_dir))

    def test_absolute_and_home_paths_remain_independent_of_config_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "config.json")
            abs_auth = os.path.join(tmp, "custom-auth")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump({"auth_dir": abs_auth}, fh)
            cfg = config_module.load(cfg_path)
            self.assertEqual(cfg.auth_dir, abs_auth)
            self.assertEqual(
                config_module._resolve_path(tmp, "~/my-auth"),
                os.path.expanduser("~/my-auth"),
            )

    def test_invalid_port_booleans_and_malformed_json_are_rejected(self):
        for kwargs in (
            {"port": -1},
            {"port": 70000},
            {"port": True},
            {"fast_mode": "false"},
            {"strict_models": "yes"},
            {"model_map": ["not-a-dict"]},
            {"extra_allowed_models": "gpt-6.1-sol"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                config_module.Config(**kwargs).validate_listener()

        # Tests rely on ephemeral port=0 and empty host with api_keys.
        config_module.Config(port=0).validate_listener()
        config_module.Config(host="", api_keys=["k"]).validate_listener()

        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "config.json")
            with open(bad, "w", encoding="utf-8") as fh:
                fh.write("{not valid json")
            with self.assertRaises(ValueError):
                config_module.load(bad)


class TestRequestTranslatorFixes(unittest.TestCase):
    def test_normalize_schema_strips_unicode_properties_from_pattern_properties(self):
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string", "pattern": r"^\p{L}+$"},
            },
            "patternProperties": {
                r"^\p{N}+$": {"type": "string"},
            },
        }
        normalized = normalize_schema(schema)
        self.assertNotIn("pattern", normalized["properties"]["name"])
        self.assertNotIn("patternProperties", normalized)

        mixed = normalize_schema({
            "type": "object",
            "patternProperties": {
                r"^\p{L}+$": {"type": "string"},
                r"^[a-z]+$": {"type": "number"},
            },
        })
        self.assertEqual(list(mixed["patternProperties"].keys()), [r"^[a-z]+$"])

    def test_boolean_tokens_are_not_treated_as_integers(self):
        body = RequestTranslator().translate(
            {
                "max_tokens": True,
                "thinking": {"type": "enabled", "budget_tokens": True},
                "messages": [{"role": "user", "content": [{"type": "text", "text": None}]}],
            },
            "gpt-6.1-sol",
            "sess",
            siwc=True,
        )
        self.assertNotIn("max_output_tokens", body)
        self.assertEqual(body["reasoning"]["effort"], "medium")
        self.assertEqual(body["input"][0]["content"][0]["text"], "")
        self.assertEqual(
            RequestTranslator._tool_result_output([{"type": "text", "text": None}]),
            [{"type": "input_text", "text": ""}],
        )


class TestResponseTranslatorFixes(unittest.TestCase):
    def test_stream_on_error_handles_string_error_payload(self):
        tr = StreamTranslator()
        chunks = tr.feed({"event": "error", "data": {"error": "plain string error"}})
        joined = "".join(chunks)
        self.assertIn("plain string error", joined)
        self.assertTrue(tr.finished)

    def test_map_usage_ignores_boolean_reasoning_tokens(self):
        mapped = map_usage({
            "input_tokens": 10,
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": True},
        })
        self.assertNotIn("output_tokens_details", mapped)

    def test_fallback_message_ids_are_unique(self):
        tr1 = StreamTranslator()
        tr2 = StreamTranslator()
        msg1 = json.loads(tr1._ensure_message_started()[0].split("data: ", 1)[1])["message"]["id"]
        msg2 = json.loads(tr2._ensure_message_started()[0].split("data: ", 1)[1])["message"]["id"]
        self.assertNotEqual(msg1, msg2)


class TestUpstreamFixes(unittest.TestCase):
    def test_fetch_models_rejects_non_dict_and_invalid_json(self):
        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        for payload in (b"[]", b"not-json"):
            with self.subTest(payload=payload):
                with mock.patch("claude_gpt_gateway.upstream._opener") as opener:
                    opener.return_value.open.return_value = FakeResp(payload)
                    with self.assertRaises(upstream_module.UpstreamError) as ctx:
                        upstream_module.fetch_models("http://example.invalid/v1", "tok")
                    self.assertEqual(ctx.exception.status, 502)

    def test_map_upstream_error_handles_string_error_field(self):
        status, envelope = upstream_module.map_upstream_error(
            upstream_module.UpstreamError(400, "Upstream HTTP 400", json.dumps({"error": "bad input"}))
        )
        self.assertEqual(status, 400)
        self.assertEqual(envelope["error"]["message"], "bad input")

    def test_siwc_user_agent_reflects_platform(self):
        expected_sys = platform.system().lower() or "unknown"
        expected_arch = platform.machine().lower() or "unknown"
        self.assertIn(expected_sys, upstream_module.SIWC_USER_AGENT)
        self.assertIn(expected_arch, upstream_module.SIWC_USER_AGENT)


class TestServerStreamingFixes(unittest.TestCase):
    def test_write_chunk_ignores_empty_bytes(self):
        handler = object.__new__(server_module.Handler)
        handler.wfile = io.BytesIO()
        handler._write_chunk(b"")
        self.assertEqual(handler.wfile.getvalue(), b"")

    def test_streaming_upstream_error_flushes_eof_chunk_and_closes_connection(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = auth_module.CredentialStore(tmp)
            store.save(auth_module.Credential(
                type="siwc",
                account_id="acc",
                email="u@example.invalid",
                access_token="at",
                refresh_token="rt",
                client_id="cid",
                expired="2999-01-01T00:00:00Z",
            ))
            cfg = config_module.Config(
                host="127.0.0.1",
                port=0,
                api_keys=["local-key"],
                auth_dir=tmp,
                extra_allowed_models=["gpt-6.1-sol"],
            )
            handler_cls = type(
                "TestHandler",
                (server_module.Handler,),
                {
                    "config": cfg,
                    "store": store,
                    "models": mock.Mock(get=lambda *a, **k: [], slugs=lambda: set(), metadata=lambda m: None),
                },
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                err = upstream_module.UpstreamError(502, "Upstream down", '{"error":"boom"}')
                with mock.patch("claude_gpt_gateway.upstream.open_stream", side_effect=err):
                    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
                    conn.request(
                        "POST",
                        "/v1/messages",
                        body=json.dumps({
                            "model": "gpt-6.1-sol",
                            "stream": True,
                            "messages": [{"role": "user", "content": "hi"}],
                        }),
                        headers={"content-type": "application/json", "x-api-key": "local-key"},
                    )
                    resp = conn.getresponse()
                    raw = resp.read().decode("utf-8")
                    conn.close()
                self.assertEqual(resp.status, 502)
                self.assertEqual(resp.getheader("connection"), "close")
                self.assertIn("event: error", raw)
                self.assertIn("boom", raw)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(5)


class TestAuthAndCLIFixes(unittest.TestCase):
    def test_post_form_refuses_redirects(self):
        class RedirectHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/steal")
                self.send_header("Content-Length", "0")
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/token"
            with self.assertRaisesRegex(auth_module.AuthError, "редирект"):
                auth_module._post_form(url, {"grant_type": "refresh_token"})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)

    def test_non_numeric_expires_in_raises_auth_error(self):
        with self.assertRaises(auth_module.AuthError):
            auth_module._credential_from_token_response({
                "access_token": "at",
                "expires_in": "not-a-number",
            })

    def test_callback_server_rejects_mismatched_state(self):
        real_http_server = auth_module.ThreadingHTTPServer

        def ephemeral_server(addr, handler):
            srv = real_http_server((addr[0], 0), handler)
            actual_port = srv.server_address[1]

            def send_callback():
                urllib.request.urlopen(
                    f"http://127.0.0.1:{actual_port}/auth/callback?code=abc&state=wrong"
                ).read()

            threading.Thread(target=send_callback, daemon=True).start()
            return srv

        with mock.patch.object(auth_module, "ThreadingHTTPServer", side_effect=ephemeral_server):
            with self.assertRaisesRegex(auth_module.AuthError, "state"):
                auth_module._run_callback_server("https://example.invalid/auth", "expected-state", False, 5)

    def test_keygen_works_without_loading_config_and_status_includes_flow(self):
        with mock.patch.object(config_module, "load", side_effect=AssertionError("should not load config")):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_module.main(["keygen"])
            self.assertEqual(rc, 0)
            self.assertTrue(out.getvalue().strip())

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump({"auth_dir": os.path.join(tmp, "auth")}, fh)
            store = auth_module.CredentialStore(os.path.join(tmp, "auth"))
            store.save(auth_module.Credential(
                type="siwc",
                account_id="acc",
                email="u@example.invalid",
                access_token="at",
                expired="2999-01-01T00:00:00Z",
            ))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_module.main(["status", "--config", cfg_path])
            self.assertEqual(rc, 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["credential"]["flow"], "siwc")


if __name__ == "__main__":
    unittest.main(verbosity=2)
