"""Gateway API contract and regression tests; only temporary files/local mocks."""

import contextlib
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from claude_gpt_gateway import upstream
from claude_gpt_gateway.auth import Credential
from claude_gpt_gateway.config import Config, is_loopback, load
from claude_gpt_gateway.models_registry import RemoteModelRegistry
from claude_gpt_gateway.server import Handler, serve
from claude_gpt_gateway.translate_request import RequestTranslator


def sse(events, *, named=False):
    return io.BytesIO(b"".join(
        ((f"event: {name}\n" if named else "") +
         "data: " + json.dumps({"type": name, **data}) + "\n\n").encode()
        for name, data in events
    ))


def completed(output=None):
    return ("response.completed", {"response": {
        "id": "r", "model": "gpt-6.1-sol", "status": "completed",
        "output": output if output is not None else [{"type": "message", "content": [
            {"type": "output_text", "text": "ok"}]}],
        "usage": {"input_tokens": 30, "output_tokens": 12,
                  "output_tokens_details": {"reasoning_tokens": 10}},
    }})


@contextlib.contextmanager
def running_server(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


class TestRequestContract(unittest.TestCase):
    def translate(self, payload, model="gpt-6.1-sol"):
        return RequestTranslator().translate({"messages": [], **payload}, model, "s", siwc=True)

    def test_explicit_efforts_reach_the_selected_model(self):
        for effort in ("low", "medium", "high", "xhigh", "max"):
            for thinking in ({"type": "adaptive"}, {"type": "enabled", "budget_tokens": 1024}, {}):
                with self.subTest(effort=effort, thinking=thinking):
                    body = self.translate({"thinking": thinking, "output_config": {"effort": effort}})
                    self.assertEqual(body["reasoning"], {"effort": effort, "summary": "auto"})

    def test_max_effort_is_model_specific(self):
        payload = {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}
        for model, expected in (("gpt-5.2", "xhigh"), ("gpt-5.2-2025-12-11", "xhigh"),
                                ("gpt-5", "high"), ("gpt-6.1-sol", "max")):
            with self.subTest(model=model):
                self.assertEqual(self.translate(payload, model)["reasoning"]["effort"], expected)
        with self.assertRaisesRegex(ValueError, "effort"):
            self.translate({"output_config": {"effort": "typo"}})

    def test_disabled_and_minimal_reasoning_follow_model_support(self):
        body = self.translate({"thinking": {"type": "disabled"}}, "gpt-5.2")
        self.assertEqual(body["reasoning"], {"effort": "none"})
        with self.assertRaisesRegex(ValueError, "отключение"):
            self.translate({"thinking": {"type": "disabled"}})
        body = self.translate({"thinking": {"type": "enabled", "budget_tokens": 256}})
        self.assertEqual(body["reasoning"]["effort"], "low")

    def test_structured_output_schema_is_not_dropped_or_weakened(self):
        schema = {"type": "object", "properties": {"answer": {"type": "string"}},
                  "required": ["answer"], "additionalProperties": False}
        body = self.translate({"output_config": {"format": {"type": "json_schema", "schema": schema}}})
        self.assertEqual(body["text"]["format"], {
            "type": "json_schema", "name": "response", "strict": True, "schema": schema,
        })
        self.assertIsNot(body["text"]["format"]["schema"], schema)
        for value in ({"type": "unknown"}, {"type": "json_schema"}, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.translate({"output_config": {"format": value}})

    def test_tool_images_and_documents_are_structured_content(self):
        output = RequestTranslator._tool_result_output([
            {"type": "text", "text": "Screenshot"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA="}},
            {"type": "document", "source": {"type": "text", "data": "SGVsbG8="}},
        ])
        self.assertEqual(output, [
            {"type": "input_text", "text": "Screenshot"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAA="},
            {"type": "input_text", "text": "SGVsbG8="},
        ])
        self.assertEqual(RequestTranslator._tool_result_output("plain"), "plain")

    def test_text_documents_preserve_literal_utf8_and_empty_text(self):
        for text in ("SGVsbG8=", "Привет\nworld", ""):
            with self.subTest(text=text):
                body = self.translate({"messages": [{"role": "user", "content": [
                    {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": text}},
                ]}]})
                self.assertEqual(body["input"][0]["content"], [{"type": "input_text", "text": text}])


class TestSSEContract(unittest.TestCase):
    def test_data_only_response_events_are_recognized(self):
        stream = sse([("response.created", {"response": {"id": "r"}}), completed()])
        events = list(upstream.parse_sse_lines(stream))
        self.assertEqual([e["event"] for e in events], ["response.created", "response.completed"])

    def test_default_message_event_uses_json_type(self):
        stream = io.BytesIO(b'event: message\ndata: {"type":"response.completed","response":{}}\n\n')
        self.assertEqual(list(upstream.parse_sse_lines(stream))[0]["event"], "response.completed")

    def test_invalid_json_utf8_and_nonobjects_are_errors(self):
        for raw in (b'data: {broken}\n\n', b'data: []\n\n', b'data: {"delta":"\xff"}\n\n'):
            with self.subTest(raw=raw), self.assertRaises(upstream.UpstreamError):
                list(upstream.parse_sse_lines(io.BytesIO(raw)))

    def test_multiline_comments_eof_and_done(self):
        raw = b': keepalive\r\ndata: {"type":\r\ndata: "response.completed", "response":{}}\r\n\r\ndata: [DONE]\n\n'
        self.assertEqual(len(list(upstream.parse_sse_lines(io.BytesIO(raw)))), 1)
        raw = b'data: {"type":"response.completed","response":{}}'
        self.assertEqual(list(upstream.parse_sse_lines(io.BytesIO(raw)))[0]["event"], "response.completed")

    def test_inference_redirect_does_not_forward_credentials(self):
        class Redirect(BaseHTTPRequestHandler):
            leaked = False

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length", "0")))
                self.send_response(302)
                self.send_header("location", f"http://127.0.0.1:{self.server.server_port}/leak")
                self.send_header("content-length", "0")
                self.end_headers()

            def do_GET(self):
                type(self).leaked = True
                self.send_response(200)
                self.send_header("content-length", "0")
                self.end_headers()

        with running_server(Redirect) as port:
            with self.assertRaises(upstream.UpstreamError) as error:
                upstream.open_stream(f"http://127.0.0.1:{port}", {}, {"Authorization": "Bearer fake"}, 3)
            self.assertEqual(error.exception.status, 502)
            self.assertFalse(Redirect.leaked)


class TestGatewayHTTPContract(unittest.TestCase):
    def setUp(self):
        self.config = Config(host="127.0.0.1", api_keys=["local-test"],
                             default_model="gpt-6.1-sol", extra_allowed_models=["gpt-6.1-sol"],
                             timeout_seconds=3)
        self.cred = Credential(type="siwc", access_token="fake-at", account_id="fake-account")
        store = mock.Mock()
        store.get_valid_access_token.side_effect = lambda: ("fake-at", self.cred)
        registry = mock.Mock(spec=RemoteModelRegistry)
        registry.get.return_value = []
        registry.slugs.return_value = set()
        registry.metadata.return_value = None
        self.handler = type("TestHandler", (Handler,), {
            "config": self.config, "store": store,
            "models": registry, "_log": lambda *args: None,
        })
        self.server_context = running_server(self.handler)
        self.port = self.server_context.__enter__()
        self.addCleanup(self.server_context.__exit__, None, None, None)

    def post(self, events, *, streaming=False, extra=None):
        payload = {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "test"}],
                   "max_tokens": 1000, "stream": streaming, **(extra or {})}
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(connection.close)
        with mock.patch.object(upstream, "open_stream", return_value=sse(events)) as opened:
            connection.request("POST", "/v1/messages", json.dumps(payload), {"x-api-key": "local-test"})
            response = connection.getresponse()
            body = response.read().decode()
        return response.status, body, opened

    def test_all_efforts_reach_correct_endpoints_with_correct_headers(self):
        for flow in ("siwc", "codex"):
            self.cred.type = flow
            for effort in ("low", "medium", "high", "max"):
                with self.subTest(flow=flow, effort=effort):
                    status, body, opened = self.post([completed()], extra={
                        "thinking": {"type": "enabled", "budget_tokens": 1024},
                        "output_config": {"effort": effort}, "metadata": [],
                    })
                    self.assertEqual(status, 200, body)
                    base, payload, headers, timeout = opened.call_args.args
                    self.assertEqual(payload["reasoning"]["effort"], effort)
                    self.assertEqual(headers["Authorization"], "Bearer fake-at")
                    self.assertEqual(base, "https://api.openai.com/v1" if flow == "siwc" else self.config.upstream_base_url)
                    self.assertEqual("ChatGPT-Account-Id" in headers, flow == "codex")

    def test_terminal_only_and_data_only_response(self):
        for streaming in (False, True):
            status, body, _ = self.post([completed()], streaming=streaming)
            self.assertEqual(status, 200, body)
            if streaming:
                self.assertIn("message_stop", body)
                self.assertIn('"text": "ok"', body)
            else:
                self.assertEqual(json.loads(body)["content"][0]["text"], "ok")

    def test_truncated_upstream_is_not_success(self):
        events = [("response.created", {"response": {"id": "r", "model": "m"}}),
                  ("response.output_text.delta", {"delta": "partial"})]
        for streaming in (False, True):
            status, body, _ = self.post(events, streaming=streaming)
            if streaming:
                self.assertEqual(status, 200)
                self.assertIn("event: error", body)
                self.assertNotIn("event: message_stop", body)
            else:
                self.assertEqual(status, 502, body)

    def test_malformed_tool_returns_http_error_not_default_input(self):
        event = completed([{"type": "function_call", "call_id": "c", "name": "tool", "arguments": '{"path":'}])
        status, body, _ = self.post([event])
        self.assertEqual(status, 502, body)
        self.assertEqual(json.loads(body)["type"], "error")

    def test_nested_stream_error_is_preserved(self):
        status, body, _ = self.post([("error", {"error": {"type": "server_error", "message": "boom"}})])
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(body)["error"]["message"], "boom")

    def test_interrupted_nonstream_returns_json_error(self):
        class Interrupted:
            def readline(self):
                raise http.client.IncompleteRead(b"partial")

            def close(self):
                pass

        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(connection.close)
        with mock.patch.object(upstream, "open_stream", return_value=Interrupted()):
            connection.request("POST", "/v1/messages", '{"messages":[]}', {"x-api-key": "local-test"})
            response = connection.getresponse()
            self.assertEqual(response.status, 502)
            self.assertEqual(json.loads(response.read())["type"], "error")

    def test_rejected_posts_close_instead_of_reusing_unread_bodies(self):
        for route, key, status in (("/v1/messages", "bad", 401), ("/unknown", "local-test", 404)):
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            self.addCleanup(connection.close)
            connection.request("POST", route, '{"unread":true}', {"x-api-key": key})
            response = connection.getresponse()
            self.assertEqual(response.status, status)
            self.assertTrue(response.will_close)
            response.read()
            self.cred.type = "codex"  # don't invoke remote SIWC catalog
            connection.request("GET", "/v1/models", headers={"x-api-key": "local-test"})
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            response.read()

    def test_unsafe_listener_cannot_authorize_even_if_constructed_directly(self):
        self.config.api_keys = []
        self.config.host = "0.0.0.0"
        status, _, opened = self.post([completed()])
        self.assertEqual(status, 401)
        opened.assert_not_called()

    def test_native_discovery_exposes_transparent_alias_and_active_window(self):
        self.config.claude_code_discovery = True
        self.config.model_max_output_tokens = 128000
        self.handler.models.get.return_value = [{
            "id": "gpt-new", "display_name": "New GPT", "context_window": 500000,
            "max_context_window": 872000, "supported_reasoning_levels": ["low", "high", "max"],
        }]
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(connection.close)
        connection.request("GET", "/v1/models?limit=1000", headers={"x-api-key": "local-test"})
        response = connection.getresponse()
        body = json.loads(response.read())
        self.assertEqual(response.status, 200)
        row = next(m for m in body["data"] if m["id"] == "anthropic/gpt-new")
        self.assertEqual(row["display_name"], "New GPT")
        self.assertEqual(row["upstream_model"], "gpt-new")
        self.assertEqual(row["max_input_tokens"], 500000)
        self.assertEqual(row["max_tokens"], 128000)
        self.assertNotIn(872000, row.values())
        self.assertFalse(body["has_more"])
        connection.request("GET", "/v1/models/anthropic%2Fgpt-new", headers={"x-api-key": "local-test"})
        response = connection.getresponse()
        self.assertEqual(json.loads(response.read()), row)

    def test_discovery_alias_resolves_to_live_model_not_anthropic(self):
        self.config.claude_code_discovery = True
        self.handler.models.get.return_value = [{"id": "gpt-new", "display_name": "New GPT"}]
        self.handler.models.slugs.return_value = {"gpt-new"}
        self.handler.models.metadata.return_value = {"supported_reasoning_levels": ["low", "max"]}
        status, body, opened = self.post([completed()], extra={
            "model": "anthropic/gpt-new", "output_config": {"effort": "max"},
        })
        self.assertEqual(status, 200, body)
        self.assertEqual(opened.call_args.args[1]["model"], "gpt-new")
        self.assertEqual(opened.call_args.args[1]["reasoning"]["effort"], "max")

    def test_discovery_alias_does_not_bypass_model_allowlist(self):
        self.config.claude_code_discovery = True
        status, body, opened = self.post([completed()], extra={"model": "anthropic/not-allowed"})
        self.assertEqual(status, 400, body)
        opened.assert_not_called()

    def test_long_reasoning_policy_reaches_upstream_without_inflating_helpers(self):
        self.config.reasoning_output_tokens = 128000
        self.config.model_max_output_tokens = 128000
        self.handler.models.metadata.return_value = {"supported_reasoning_levels": ["low", "xhigh", "max"]}
        for effort, expected in (("max", 128000), ("xhigh", 128000), ("low", 1000)):
            status, body, opened = self.post([completed()], extra={"output_config": {"effort": effort}})
            self.assertEqual(status, 200, body)
            self.assertEqual(opened.call_args.args[1]["max_output_tokens"], expected)

    def test_token_counter_is_marked_as_an_estimate(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(connection.close)
        connection.request("POST", "/v1/messages/count_tokens", '{"messages":[]}',
                           {"x-api-key": "local-test"})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("x-gateway-token-counting"), "estimate")
        self.assertGreater(json.loads(response.read())["input_tokens"], 0)

    def test_invalid_request_framing_is_rejected_and_closed(self):
        for headers in ({"Content-Length": "-1"}, {"Content-Length": "33554433"},
                        {"Transfer-Encoding": "chunked"}, {"Content-Length": "bad"}):
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            self.addCleanup(connection.close)
            connection.request("POST", "/v1/messages", b"", {"x-api-key": "local-test", **headers})
            response = connection.getresponse()
            self.assertIn(response.status, (400, 413))
            self.assertTrue(response.will_close)
            response.read()


class TestListenerConfig(unittest.TestCase):
    def test_loopback_addresses(self):
        for host in ("127.0.0.1", "127.2.3.4", "::1", "localhost", "::ffff:127.0.0.1"):
            self.assertTrue(is_loopback(host), host)
            Config(host=host).validate_listener()
        for host in ("0.0.0.0", "::", "192.168.1.1", "example.com", ""):
            self.assertFalse(is_loopback(host), host)
            with self.assertRaisesRegex(ValueError, "api_keys"):
                Config(host=host).validate_listener()
            Config(host=host, api_keys=["key"]).validate_listener()

    def test_startup_rejects_unsafe_listener_before_touching_credentials(self):
        with mock.patch("claude_gpt_gateway.server.CredentialStore") as store:
            with self.assertRaises(ValueError):
                serve(Config(host="0.0.0.0", api_keys=[]))
            store.assert_not_called()

    def test_config_load_rejects_unsafe_listener(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w") as handle:
                json.dump({"host": "0.0.0.0", "api_keys": [], "auth_dir": os.path.join(tmp, "auth")}, handle)
            with self.assertRaises(ValueError):
                load(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
