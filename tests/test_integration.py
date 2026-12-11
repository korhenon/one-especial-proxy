"""Интеграционные тесты: HTTP-сервер + mock ChatGPT Codex backend."""

import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from claude_gpt_gateway.auth import Credential, CredentialStore
from claude_gpt_gateway.config import Config
from claude_gpt_gateway.server import Handler, serve

SSE_TEXT_STREAM = [
    ('response.created', {"response": {"id": "resp_it1", "model": "gpt-6.1-sol", "status": "in_progress"}}),
    ('response.output_item.added', {"item": {"type": "message", "role": "assistant"}, "output_index": 0}),
    ('response.content_part.added', {"part": {"type": "output_text", "text": ""}, "output_index": 0}),
    ('response.output_text.delta', {"delta": "Integration "}),
    ('response.output_text.delta', {"delta": "ok"}),
    ('response.content_part.done', {"part": {"type": "output_text", "text": "Integration ok"}}),
    ('response.output_item.done', {"item": {"type": "message", "content": [{"type": "output_text", "text": "Integration ok"}]}, "output_index": 0}),
    ('response.completed', {"response": {
        "id": "resp_it1", "model": "gpt-6.1-sol", "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "Integration ok"}]}],
        "usage": {"input_tokens": 20, "output_tokens": 3},
    }}),
]

SSE_TOOL_STREAM = [
    ('response.created', {"response": {"id": "resp_it2", "model": "gpt-6.1-sol"}}),
    ('response.output_item.added', {"item": {"type": "function_call", "call_id": "call_it", "name": "get_weather", "arguments": ""}, "output_index": 0}),
    ('response.function_call_arguments.delta', {"item_id": "fc_it", "output_index": 0, "delta": '{"city": "Oslo"}'}),
    ('response.function_call_arguments.done', {"item_id": "fc_it", "output_index": 0, "arguments": '{"city": "Oslo"}'}),
    ('response.output_item.done', {"item": {"type": "function_call", "call_id": "call_it", "name": "get_weather", "arguments": '{"city": "Oslo"}'}, "output_index": 0}),
    ('response.completed', {"response": {
        "id": "resp_it2", "model": "gpt-6.1-sol", "status": "completed",
        "output": [{"type": "function_call", "call_id": "call_it", "name": "get_weather", "arguments": '{"city": "Oslo"}'}],
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }}),
]


class MockBackend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    fail_with = None   # (status, body) для проверки ошибок
    last_request = None

    def log_message(self, *a):
        pass

    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).last_request = {"headers": dict(self.headers), "body": body}
        if self.fail_with:
            status, err_body = self.fail_with
            data = err_body.encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        # выбираем сценарий по наличию tools
        events = SSE_TOOL_STREAM if body.get("tools") else SSE_TEXT_STREAM
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        for name, data in events:
            chunk = f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()
            self.wfile.write(b"%x\r\n" % len(chunk))
            self.wfile.write(chunk)
            self.wfile.write(b"\r\n")
            self.wfile.flush()
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # gateway may close immediately after the terminal event


def _post(url, payload, key=None):
    headers = {"content-type": "application/json"}
    if key:
        headers["x-api-key"] = key
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=30) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


class TestIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.tmp = tempfile.mkdtemp(prefix="cgg-it-")
        cls.auth_dir = os.path.join(cls.tmp, "auth")
        os.makedirs(cls.auth_dir)

        # mock backend
        cls.backend = ThreadingHTTPServer(("127.0.0.1", 0), MockBackend)
        cls.backend.daemon_threads = True
        cls.backend_port = cls.backend.server_address[1]
        threading.Thread(target=cls.backend.serve_forever, daemon=True).start()

        # gateway
        config = Config(
            host="127.0.0.1",
            port=0,  # ephemeral
            api_keys=["it-local-key"],
            auth_dir=cls.auth_dir,
            upstream_base_url=f"http://127.0.0.1:{cls.backend_port}",
            model_map={"gpt-6.1-sol": "gpt-6.1-sol", "claude-sonnet-5": "gpt-6.1-sol"},
            claude_fallback_model="gpt-6.1-sol",
            strict_models=True,
            default_model="gpt-6.1-sol",
            timeout_seconds=30,
        )
        # credential в auth_dir (в будущем — expiry, чтобы refresh не срабатывал)
        store = CredentialStore(cls.auth_dir)
        cred = Credential(
            type="codex", access_token="at-123", refresh_token="rt-123",
            account_id="acct-1", email="it@test", plan_type="plus",
            expired="2099-01-01T00:00:00Z", last_refresh="2026-01-01T00:00:00Z",
        )
        store.save(cred)

        Handler.config = config
        Handler.store = store
        cls.gateway = ThreadingHTTPServer((config.host, 0), Handler)
        cls.gateway.daemon_threads = True
        cls.gateway_port = cls.gateway.server_address[1]
        threading.Thread(target=cls.gateway.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.gateway_port}"
        time.sleep(0.2)

    @classmethod
    def tearDownClass(cls):
        cls.gateway.shutdown()
        cls.backend.shutdown()

    def setUp(self):
        MockBackend.fail_with = None
        MockBackend.last_request = None

    # --- тесты ---

    def test_auth_required(self):
        status, body = _post(f"{self.base}/v1/messages", {"model": "gpt-6.1-sol", "max_tokens": 10, "messages": []})
        self.assertEqual(status, 401)
        self.assertIn("authentication_error", body)

    def test_model_whitelist(self):
        status, body = _post(f"{self.base}/v1/messages",
                             {"model": "gpt-secret", "max_tokens": 10, "messages": []}, key="it-local-key")
        self.assertEqual(status, 400)
        self.assertIn("не разрешена", body)

    def test_claude_alias_remap(self):
        status, body = _post(f"{self.base}/v1/messages", {
            "model": "claude-sonnet-5", "max_tokens": 100, "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        }, key="it-local-key")
        self.assertEqual(status, 200, body)
        self.assertEqual(MockBackend.last_request["body"]["model"], "gpt-6.1-sol")

    def test_unknown_claude_fallback(self):
        status, _ = _post(f"{self.base}/v1/messages", {
            "model": "claude-haiku-9", "max_tokens": 100, "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        }, key="it-local-key")
        self.assertEqual(status, 200)
        self.assertEqual(MockBackend.last_request["body"]["model"], "gpt-6.1-sol")

    def test_non_stream(self):
        status, body = _post(f"{self.base}/v1/messages", {
            "model": "gpt-6.1-sol", "max_tokens": 100, "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        }, key="it-local-key")
        self.assertEqual(status, 200, body)
        msg = json.loads(body)
        self.assertEqual(msg["type"], "message")
        self.assertEqual(msg["id"], "resp_it1")
        self.assertEqual(msg["content"][0]["text"], "Integration ok")
        self.assertEqual(msg["stop_reason"], "end_turn")

    def test_document_upload_forwarded(self):
        status, body = _post(f"{self.base}/v1/messages", {
            "model": "gpt-6.1-sol", "max_tokens": 100, "stream": False,
            "messages": [{"role": "user", "content": [
                {"type": "document", "title": "notes.txt", "source": {
                    "type": "base64", "media_type": "text/plain", "data": "SGVsbG8=",
                }},
            ]}],
        }, key="it-local-key")
        self.assertEqual(status, 200, body)
        self.assertEqual(MockBackend.last_request["body"]["input"][0]["content"], [{
            "type": "input_file",
            "file_data": "data:text/plain;base64,SGVsbG8=",
            "filename": "notes.txt",
        }])

    def test_stream(self):
        req = urllib.request.Request(f"{self.base}/v1/messages",
                                     data=json.dumps({
                                         "model": "gpt-6.1-sol", "max_tokens": 100, "stream": True,
                                         "messages": [{"role": "user", "content": "hi"}],
                                     }).encode(),
                                     headers={"content-type": "application/json", "x-api-key": "it-local-key"},
                                     method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=30) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("content-type", ""))
            raw = resp.read().decode()
        events = [line[7:] for line in raw.splitlines() if line.startswith("event: ")]
        self.assertEqual(events[0], "message_start")
        self.assertEqual(events[-1], "message_stop")
        text = "".join(
            json.loads(line[6:])["delta"]["text"]
            for line in raw.splitlines()
            if line.startswith("data: ") and '"text_delta"' in line
        )
        self.assertEqual(text, "Integration ok")
        # заголовки upstream (регистр нормализуется urllib — сравниваем case-insensitive)
        sent = {k.lower(): v for k, v in MockBackend.last_request["headers"].items()}
        self.assertEqual(sent.get("authorization"), "Bearer at-123")
        self.assertEqual(sent.get("chatgpt-account-id"), "acct-1")
        self.assertEqual(sent.get("originator"), "codex-tui")
        self.assertEqual(sent.get("openai-beta"), "responses=experimental")

    def test_tool_call_stream(self):
        req = urllib.request.Request(f"{self.base}/v1/messages",
                                     data=json.dumps({
                                         "model": "gpt-6.1-sol", "max_tokens": 100, "stream": True,
                                         "tools": [{"name": "get_weather", "description": "d",
                                                    "input_schema": {"type": "object", "properties": {}}}],
                                         "messages": [{"role": "user", "content": "weather?"}],
                                     }).encode(),
                                     headers={"content-type": "application/json", "x-api-key": "it-local-key"},
                                     method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=30) as resp:
            raw = resp.read().decode()
        datas = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")]
        tool_starts = [d for d in datas if d["type"] == "content_block_start"
                       and d["content_block"]["type"] == "tool_use"]
        self.assertEqual(len(tool_starts), 1)
        self.assertEqual(tool_starts[0]["content_block"]["name"], "get_weather")
        self.assertEqual(tool_starts[0]["content_block"]["id"], "call_it")
        md = [d for d in datas if d["type"] == "message_delta"][-1]
        self.assertEqual(md["delta"]["stop_reason"], "tool_use")
        partials = "".join(d["delta"]["partial_json"] for d in datas
                           if d["type"] == "content_block_delta"
                           and d["delta"]["type"] == "input_json_delta")
        self.assertEqual(json.loads(partials), {"city": "Oslo"})

    def test_count_tokens(self):
        status, body = _post(f"{self.base}/v1/messages/count_tokens",
                             {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "hello world"}]},
                             key="it-local-key")
        self.assertEqual(status, 200, body)
        self.assertGreater(json.loads(body)["input_tokens"], 0)

    def test_upstream_error(self):
        MockBackend.fail_with = (429, json.dumps({"error": {"type": "rate_limit_error", "message": "slow down"}}))
        status, body = _post(f"{self.base}/v1/messages", {
            "model": "gpt-6.1-sol", "max_tokens": 100, "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        }, key="it-local-key")
        self.assertEqual(status, 429)
        self.assertIn("slow down", body)

    def test_models_endpoint(self):
        req = urllib.request.Request(f"{self.base}/v1/models", headers={"x-api-key": "it-local-key"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=10) as resp:
            data = json.loads(resp.read())
        ids = {m["id"] for m in data["data"]}
        self.assertIn("gpt-6.1-sol", ids)
        self.assertIn("claude-sonnet-5", ids)

    def test_usage_endpoint(self):
        report = {
            "plan_type": "plus",
            "limit_reached": False,
            "primary_window": {
                "used_percent": 37,
                "limit_window_seconds": 18000,
                "reset_at": 1234567890,
            },
        }
        with mock.patch("claude_gpt_gateway.server.upstream.fetch_usage", return_value=report) as fetch:
            req = urllib.request.Request(
                f"{self.base}/v1/usage", headers={"x-api-key": "it-local-key"}
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=10) as resp:
                data = json.loads(resp.read())
        self.assertEqual(data, report)
        fetch.assert_called_once_with("at-123", "acct-1")

    def test_usage_endpoint_requires_api_key(self):
        req = urllib.request.Request(f"{self.base}/v1/usage")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            opener.open(req, timeout=10)
        self.assertEqual(ctx.exception.code, 401)

    def test_healthz(self):
        req = urllib.request.Request(f"{self.base}/healthz")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=10) as resp:
            data = json.loads(resp.read())
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["credential"]["plan_type"], "plus")


if __name__ == "__main__":
    unittest.main(verbosity=2)
