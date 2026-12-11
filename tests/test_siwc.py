"""Тесты SIWC-потока ("Sign in with ChatGPT"): авторизация, refresh, inference."""

import base64
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from claude_gpt_gateway import auth as auth_module
from claude_gpt_gateway.auth import (
    SIWC_BOOTSTRAP_CLIENT_ID,
    SIWC_DIRECT_TOKEN_SCOPE,
    SIWC_RESOURCE,
    SIWC_STATE_FILE,
    SIWC_TOKEN_URL,
    AuthError,
    Credential,
    CredentialStore,
    _validate_siwc_token_response,
    login_siwc,
)
from claude_gpt_gateway.config import Config, load as load_config
from claude_gpt_gateway.server import Handler
from claude_gpt_gateway.translate_request import RequestTranslator
from claude_gpt_gateway.upstream import build_headers_siwc


class TestFastModeConfig(unittest.TestCase):
    def test_fast_mode_can_be_enabled_from_json(self):
        with tempfile.TemporaryDirectory(prefix="cgg-fast-config-") as tmp:
            config_path = os.path.join(tmp, "config.json")
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump({"auth_dir": os.path.join(tmp, "auth"), "fast_mode": True}, config_file)

            self.assertTrue(load_config(config_path).fast_mode)


def _make_id_token(claims: dict) -> str:
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"header.{payload}.signature"


def _token_response(**overrides) -> dict:
    resp = {
        "access_token": "siwc-at",
        "refresh_token": "siwc-rt",
        "id_token": _make_id_token({
            "sub": "user-sub-1",
            "email": "siwc@test",
            "nonce": "n-1",
            "https://api.openai.com/auth": {"chatgpt_plan_type": "plus"},
        }),
        "expires_in": 3600,
        "scope": f"openid profile email offline_access resource.invoke {SIWC_DIRECT_TOKEN_SCOPE}",
    }
    resp.update(overrides)
    return resp


class TestSSLHint(unittest.TestCase):
    """CERTIFICATE_VERIFY_FAILED (python.org Python на macOS без CA) должен
    превращаться в понятную AuthError-подсказку, а не в голый traceback."""

    def test_post_form_ssl_error_gives_hint(self):
        import ssl
        import urllib.error
        err = urllib.error.URLError(
            ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
        )
        with mock.patch("urllib.request.OpenerDirector.open", side_effect=err):
            with self.assertRaises(AuthError) as ctx:
                auth_module._post_form("https://auth.openai.com/api/accounts/oauth/token", {})
        text = str(ctx.exception)
        self.assertIn("certifi", text)
        self.assertIn("Install Certificates", text)

    def test_tls_context_uses_certifi_when_present(self):
        import ssl
        from claude_gpt_gateway import tls
        ctx = tls.get_context()
        # контекст создан и проверка сертификатов НЕ отключена
        self.assertTrue(ctx.check_hostname)
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)


class TestSIWCValidation(unittest.TestCase):
    def test_valid_response_passes(self):
        _validate_siwc_token_response(_token_response(), require_id_token=True)

    def test_missing_access_token(self):
        with self.assertRaises(AuthError):
            _validate_siwc_token_response(_token_response(access_token=""), require_id_token=False)

    def test_missing_refresh_token(self):
        # SIWC использует ротацию — refresh_token обязателен всегда.
        with self.assertRaises(AuthError):
            _validate_siwc_token_response(_token_response(refresh_token=""), require_id_token=False)

    def test_id_token_required_on_exchange(self):
        with self.assertRaises(AuthError):
            _validate_siwc_token_response(_token_response(id_token=""), require_id_token=True)
        # но не обязателен при refresh
        _validate_siwc_token_response(_token_response(id_token=""), require_id_token=False)

    def test_scope_must_include_direct_tokens(self):
        with self.assertRaises(AuthError):
            _validate_siwc_token_response(
                _token_response(scope="openid profile email offline_access resource.invoke"),
                require_id_token=False,
            )

    def test_bad_expires_in(self):
        with self.assertRaises(AuthError):
            _validate_siwc_token_response(_token_response(expires_in=0), require_id_token=False)
        with self.assertRaises(AuthError):
            _validate_siwc_token_response(_token_response(expires_in=None), require_id_token=False)


class TestSIWCState(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cgg-siwc-")
        self.store = CredentialStore(self.tmp)

    def test_ext_agent_host_id_is_urn_uuid_and_stable(self):
        s1 = self.store.get_siwc_state()
        s2 = self.store.get_siwc_state()
        self.assertTrue(s1["ext_agent_host_id"].startswith("urn:uuid:"))
        self.assertEqual(s1["ext_agent_host_id"], s2["ext_agent_host_id"])
        self.assertEqual(s1["device_id"], s1["ext_agent_host_id"][len("urn:uuid:"):])
        # файл состояния существует и не считается credential
        self.assertTrue(os.path.exists(os.path.join(self.tmp, SIWC_STATE_FILE)))
        self.assertNotIn(
            os.path.join(self.tmp, SIWC_STATE_FILE), self.store.list_files()
        )

    def test_corrupt_state_regenerates(self):
        with open(os.path.join(self.tmp, SIWC_STATE_FILE), "w") as fh:
            fh.write("{not json")
        s = self.store.get_siwc_state()
        self.assertTrue(s["ext_agent_host_id"].startswith("urn:uuid:"))

    def test_siwc_filename_prefix(self):
        cred = Credential(type="siwc", access_token="at", account_id="acct-s", email="s@t", plan_type="plus")
        self.assertTrue(self.store.filename_for(cred).startswith("siwc-"))
        codex_cred = Credential(type="codex", access_token="at", account_id="acct-c", email="c@t")
        self.assertTrue(self.store.filename_for(codex_cred).startswith("codex-"))


class TestSIWCLogin(unittest.TestCase):
    """login_siwc с моками _post_form и callback-сервера (без сети/браузера)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cgg-siwc-login-")
        self.store = CredentialStore(self.tmp)

    def _run_login(self, callback_result, token_resp):
        # детерминированные state/nonce: "n-1" совпадает с nonce в _token_response
        with mock.patch.object(auth_module, "_post_form", return_value=token_resp) as post, \
             mock.patch.object(auth_module, "_run_callback_server", return_value=callback_result), \
             mock.patch.object(auth_module.secrets, "token_urlsafe", return_value="n-1"):
            cred = login_siwc(self.store, open_browser=False)
        return cred, post

    def test_first_login_persists_issued_client_id(self):
        cred, post = self._run_login(
            {"code": "c1", "state": "s", "error": "", "client_id": "oaiapp_issued_99"},
            _token_response(),
        )
        self.assertEqual(cred.type, "siwc")
        self.assertEqual(cred.client_id, "oaiapp_issued_99")
        # обмен кода использует ВЫДАННЫЙ client_id, endpoint SIWC, resource
        args, kwargs = post.call_args
        self.assertEqual(args[0], SIWC_TOKEN_URL)
        self.assertEqual(args[1]["client_id"], "oaiapp_issued_99")
        self.assertEqual(args[1]["resource"], SIWC_RESOURCE)
        self.assertEqual(args[1]["grant_type"], "authorization_code")
        # состояние сохранено
        state = self.store.get_siwc_state()
        self.assertEqual(state["client_id"], "oaiapp_issued_99")
        # claims: sub как account_id (SIWC id_token), email, plan
        self.assertEqual(cred.account_id, "user-sub-1")
        self.assertEqual(cred.email, "siwc@test")
        self.assertEqual(cred.plan_type, "plus")

    def test_first_login_requires_issued_client_id(self):
        with self.assertRaises(AuthError):
            self._run_login({"code": "c1", "state": "s", "error": "", "client_id": ""}, _token_response())
        with self.assertRaises(AuthError):
            self._run_login(
                {"code": "c1", "state": "s", "error": "", "client_id": SIWC_BOOTSTRAP_CLIENT_ID},
                _token_response(),
            )

    def test_reauth_uses_saved_client_id_and_rejects_mismatch(self):
        state = self.store.get_siwc_state()
        state["client_id"] = "oaiapp_saved_1"
        self.store.save_siwc_state(state)
        # совпадающий — ок
        cred, _ = self._run_login(
            {"code": "c", "state": "s", "error": "", "client_id": "oaiapp_saved_1"},
            _token_response(),
        )
        self.assertEqual(cred.client_id, "oaiapp_saved_1")
        # несовпадающий — ошибка
        with self.assertRaises(AuthError):
            self._run_login(
                {"code": "c", "state": "s", "error": "", "client_id": "oaiapp_other"},
                _token_response(),
            )

    def test_nonce_mismatch_rejected(self):
        bad = _token_response(id_token=_make_id_token({"sub": "u", "nonce": "wrong"}))
        with mock.patch.object(auth_module, "_post_form", return_value=bad), \
             mock.patch.object(auth_module, "_run_callback_server",
                               return_value={"code": "c", "state": "s", "error": "", "client_id": "oaiapp_x"}), \
             mock.patch.object(auth_module.secrets, "token_urlsafe", return_value="n-1"):
            # state == nonce == "n-1"; в id_token nonce "wrong" -> отказ
            with self.assertRaises(AuthError):
                login_siwc(self.store, open_browser=False)


class TestSIWCRefresh(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cgg-siwc-refresh-")
        self.store = CredentialStore(self.tmp)

    def test_refresh_rotates_tokens_and_keeps_client_id(self):
        old = Credential(
            type="siwc", access_token="old-at", refresh_token="old-rt",
            account_id="user-sub-1", email="siwc@test", plan_type="plus",
            expired="2020-01-01T00:00:00Z", client_id="oaiapp_saved_1",
        )
        self.store.save(old)
        rotated = _token_response(access_token="new-at", refresh_token="new-rt", id_token="")
        with mock.patch.object(auth_module, "_post_form", return_value=rotated) as post:
            token, cred = self.store.get_valid_access_token()
        args, _ = post.call_args
        self.assertEqual(args[0], SIWC_TOKEN_URL)
        self.assertEqual(args[1]["client_id"], "oaiapp_saved_1")
        self.assertEqual(args[1]["refresh_token"], "old-rt")
        self.assertEqual(args[1]["resource"], SIWC_RESOURCE)
        self.assertNotIn("scope", args[1])  # при refresh scope не отправляется
        self.assertEqual(token, "new-at")
        self.assertEqual(cred.refresh_token, "new-rt")  # ротация сохранена
        self.assertEqual(cred.client_id, "oaiapp_saved_1")
        # обновлённый credential перезаписан на диске
        reloaded = self.store.get_active()
        self.assertEqual(reloaded.access_token, "new-at")
        self.assertEqual(reloaded.refresh_token, "new-rt")

    def test_refresh_without_saved_client_id_uses_bootstrap(self):
        old = Credential(
            type="siwc", access_token="old-at", refresh_token="old-rt",
            expired="2020-01-01T00:00:00Z",
        )
        self.store.save(old)
        with mock.patch.object(auth_module, "_post_form", return_value=_token_response(id_token="")) as post:
            self.store.get_valid_access_token()
        self.assertEqual(post.call_args[0][1]["client_id"], SIWC_BOOTSTRAP_CLIENT_ID)

    def test_terminal_refresh_error_mentions_relogin(self):
        import io
        import urllib.error
        old = Credential(
            type="siwc", access_token="old-at", refresh_token="old-rt",
            expired="2020-01-01T00:00:00Z", client_id="oaiapp_x",
        )
        self.store.save(old)
        err = urllib.error.HTTPError(
            SIWC_TOKEN_URL, 401, "Unauthorized", {}, io.BytesIO(b'{"error":"invalid_grant"}')
        )
        with mock.patch.object(auth_module, "_post_form", side_effect=err):
            with self.assertRaises(AuthError) as ctx:
                self.store.get_valid_access_token()
        self.assertIn("login --flow siwc", str(ctx.exception))


class TestSIWCHeadersAndBody(unittest.TestCase):
    def test_headers_minimal(self):
        h = build_headers_siwc("at-1", "sess-1")
        self.assertEqual(h["Authorization"], "Bearer at-1")
        self.assertEqual(h["Accept"], "text/event-stream")
        self.assertEqual(h["session_id"], "sess-1")
        self.assertEqual(h["X-Client-Request-Id"], "sess-1")
        # Codex-заголовки запрещены на SIWC-пути
        for banned in ("Originator", "ChatGPT-Account-Id", "OpenAI-Beta", "X-Codex-Routing-Hint"):
            self.assertNotIn(banned, h)

    def test_translate_drops_empty_instructions_for_siwc(self):
        t = RequestTranslator()
        payload = {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}
        body_siwc = t.translate(payload, "m", "sess", siwc=True)
        body_codex = t.translate(payload, "m", "sess", siwc=False)
        self.assertNotIn("instructions", body_siwc)
        self.assertIn("instructions", body_codex)
        # обязательные поля SIWC по документации
        self.assertIs(body_siwc["store"], False)
        self.assertIs(body_siwc["stream"], True)

    def test_fast_mode_is_only_added_to_siwc_requests(self):
        t = RequestTranslator()
        payload = {"messages": []}

        siwc_body = t.translate(payload, "m", "sess", siwc=True, fast_mode=True)
        codex_body = t.translate(payload, "m", "sess", siwc=False, fast_mode=True)
        disabled_body = t.translate(payload, "m", "sess", siwc=True, fast_mode=False)

        self.assertEqual(siwc_body["service_tier"], "priority")
        self.assertNotIn("service_tier", codex_body)
        self.assertNotIn("service_tier", disabled_body)


# ---------------------------------------------------------------------------
# Интеграция: сервер с siwc-credential шлёт запрос на SIWC upstream
# ---------------------------------------------------------------------------

class _MockSIWCBackend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    last_request = None
    models_payload = None  # если задан — GET /models вернёт его

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            type(self).last_request = {"path": self.path, "headers": dict(self.headers), "method": "GET"}
            payload = self.models_payload or {"models": [
                {"slug": "gpt-6.1-sol", "display_name": "GPT-6.1 Sol", "visibility": "list"},
                {"slug": "gpt-6-astra", "display_name": "GPT-6 Astra", "visibility": "list"},
                {"slug": "hidden-model", "display_name": "Hidden", "visibility": "hidden"},
            ]}
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(404)
        self.send_header("content-length", "0")
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).last_request = {"path": self.path, "headers": dict(self.headers), "body": body}
        events = [
            ('response.created', {"response": {"id": "r1", "model": "gpt-6.1-sol"}}),
            ('response.output_item.added', {"item": {"type": "message", "role": "assistant"}, "output_index": 0}),
            ('response.output_text.delta', {"delta": "SIWC ok"}),
            ('response.completed', {"response": {
                "id": "r1", "model": "gpt-6.1-sol", "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "SIWC ok"}]}],
                "usage": {"input_tokens": 5, "output_tokens": 2},
            }}),
        ]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        for name, data in events:
            chunk = f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()
            self.wfile.write(b"%x\r\n" % len(chunk))
            self.wfile.write(chunk)
            self.wfile.write(b"\r\n")
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # gateway may close immediately after the terminal event


class TestSIWCIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="cgg-siwc-it-")
        cls.auth_dir = os.path.join(cls.tmp, "auth")
        os.makedirs(cls.auth_dir)

        cls.backend = ThreadingHTTPServer(("127.0.0.1", 0), _MockSIWCBackend)
        cls.backend.daemon_threads = True
        cls.backend_port = cls.backend.server_address[1]
        threading.Thread(target=cls.backend.serve_forever, daemon=True).start()

        store = CredentialStore(cls.auth_dir)
        store.save(Credential(
            type="siwc", access_token="siwc-at", refresh_token="siwc-rt",
            account_id="user-sub-1", email="siwc@test", plan_type="plus",
            expired="2099-01-01T00:00:00Z", client_id="oaiapp_saved_1",
        ))

        cls.config = Config(
            host="127.0.0.1", port=0, api_keys=["siwc-key"], auth_dir=cls.auth_dir,
            upstream_base_url="http://127.0.0.1:1",  # codex-путь не должен использоваться
            siwc_upstream_base_url=f"http://127.0.0.1:{cls.backend_port}/v1",
            model_map={"gpt-6.1-sol": "gpt-6.1-sol"}, strict_models=True,
            default_model="gpt-6.1-sol", timeout_seconds=30,
        )
        from claude_gpt_gateway.models_registry import RemoteModelRegistry
        Handler.config = cls.config
        Handler.store = store
        Handler.models = RemoteModelRegistry(cls.config.siwc_upstream_base_url)
        cls.gateway = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.gateway.daemon_threads = True
        cls.gateway_port = cls.gateway.server_address[1]
        threading.Thread(target=cls.gateway.serve_forever, daemon=True).start()
        time.sleep(0.2)

    @classmethod
    def tearDownClass(cls):
        cls.gateway.shutdown()
        cls.backend.shutdown()

    def setUp(self):
        _MockSIWCBackend.last_request = None
        _MockSIWCBackend.models_payload = None
        # Each test starts with a cold catalog; inference now refreshes the
        # registry too, so sharing it would hide the expected HTTP GET.
        from claude_gpt_gateway.models_registry import RemoteModelRegistry
        Handler.models = RemoteModelRegistry(self.config.siwc_upstream_base_url)

    def _get(self, path, key="siwc-key"):
        import urllib.request
        import urllib.error
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.gateway_port}{path}",
            headers={"x-api-key": key}, method="GET",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode())

    def test_request_uses_siwc_upstream_and_headers(self):
        import urllib.request
        import urllib.error
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.gateway_port}/v1/messages",
            data=json.dumps({
                "model": "gpt-6.1-sol", "max_tokens": 16, "stream": False,
                "messages": [{"role": "user", "content": "ping"}],
            }).encode(),
            headers={"content-type": "application/json", "x-api-key": "siwc-key"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=30) as resp:
            message = json.loads(resp.read().decode())
        self.assertEqual(message["content"][0]["text"], "SIWC ok")

        last = _MockSIWCBackend.last_request
        self.assertIsNotNone(last, "SIWC backend не получил запрос")
        self.assertEqual(last["path"], "/v1/responses")
        headers = {k.lower(): v for k, v in last["headers"].items()}
        self.assertEqual(headers["authorization"], "Bearer siwc-at")
        for banned in ("originator", "chatgpt-account-id", "openai-beta", "x-codex-routing-hint"):
            self.assertNotIn(banned, headers)
        self.assertIs(last["body"]["store"], False)
        self.assertIs(last["body"]["stream"], True)
        self.assertNotIn("instructions", last["body"])
        self.assertEqual(last["body"]["model"], "gpt-6.1-sol")
        self.assertNotIn("service_tier", last["body"])

    def test_fast_mode_from_config_is_sent_to_siwc(self):
        import urllib.request

        self.config.fast_mode = True
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{self.gateway_port}/v1/messages",
                data=json.dumps({
                    "model": "gpt-6.1-sol", "max_tokens": 16, "stream": False,
                    "messages": [{"role": "user", "content": "ping"}],
                }).encode(),
                headers={"content-type": "application/json", "x-api-key": "siwc-key"},
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=30) as resp:
                self.assertEqual(json.loads(resp.read().decode())["content"][0]["text"], "SIWC ok")
            self.assertEqual(_MockSIWCBackend.last_request["body"]["service_tier"], "priority")
        finally:
            self.config.fast_mode = False


    def test_healthz_reports_siwc_flow(self):
        status, report = self._get("/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["credential"]["flow"], "siwc")

    def test_models_endpoint_includes_remote_catalog(self):
        # GET /v1/models проксирует api.openai.com/v1/models: только visibility=list.
        status, data = self._get("/v1/models")
        self.assertEqual(status, 200)
        ids = {m["id"] for m in data["data"]}
        self.assertIn("gpt-6.1-sol", ids)
        self.assertIn("gpt-6-astra", ids)
        self.assertNotIn("hidden-model", ids)
        # upstream-запрос ушёл с Bearer-токеном
        last = _MockSIWCBackend.last_request
        self.assertEqual(last.get("method"), "GET")
        self.assertEqual(last["headers"].get("Authorization"), "Bearer siwc-at")

    def test_remote_slug_allowed_without_model_map(self):
        # gpt-6-astra нет в model_map конфига, но она в живом каталоге — запрос проходит.
        import urllib.request
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.gateway_port}/v1/messages",
            data=json.dumps({
                "model": "gpt-6-astra", "max_tokens": 16, "stream": False,
                "messages": [{"role": "user", "content": "ping"}],
            }).encode(),
            headers={"content-type": "application/json", "x-api-key": "siwc-key"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=30) as resp:
            message = json.loads(resp.read().decode())
        self.assertEqual(message["content"][0]["text"], "SIWC ok")
        last = _MockSIWCBackend.last_request
        self.assertEqual(last["path"], "/v1/responses")
        self.assertEqual(last["body"]["model"], "gpt-6-astra")

    def test_unknown_model_still_rejected(self):
        import urllib.request
        import urllib.error
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.gateway_port}/v1/messages",
            data=json.dumps({
                "model": "totally-fake-model", "max_tokens": 16,
                "messages": [{"role": "user", "content": "ping"}],
            }).encode(),
            headers={"content-type": "application/json", "x-api-key": "siwc-key"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=30) as resp:
                status, body = resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            status, body = exc.code, json.loads(exc.read().decode())
        self.assertEqual(status, 400)
        self.assertIn("не разрешена", body["error"]["message"])


class TestRemoteModelRegistry(unittest.TestCase):
    """Юнит-тесты кэша каталога (mock fetch_models)."""

    def test_filters_and_caches(self):
        from claude_gpt_gateway.models_registry import RemoteModelRegistry
        reg = RemoteModelRegistry("http://example.invalid/v1", ttl=60)
        calls = []

        def fake_fetch(base_url, token, timeout=30):
            calls.append(token)
            return [{"slug": "m1", "display_name": "M1"}]

        with mock.patch("claude_gpt_gateway.models_registry.upstream.fetch_models", side_effect=fake_fetch):
            first = reg.get("tok")
            second = reg.get("tok")
        self.assertEqual([m["id"] for m in first], ["m1"])
        self.assertEqual(len(calls), 1, "второй get должен быть из кэша")
        self.assertEqual(second, first)
        self.assertEqual(reg.slugs(), {"m1"})

    def test_upstream_error_keeps_stale_cache(self):
        from claude_gpt_gateway.models_registry import RemoteModelRegistry
        from claude_gpt_gateway.upstream import UpstreamError
        reg = RemoteModelRegistry("http://example.invalid/v1", ttl=0)
        with mock.patch("claude_gpt_gateway.models_registry.upstream.fetch_models",
                        return_value=[{"slug": "m1", "display_name": "M1"}]):
            reg.get("tok")
        with mock.patch("claude_gpt_gateway.models_registry.upstream.fetch_models",
                        side_effect=UpstreamError(500, "boom", "{}")):
            stale = reg.get("tok", force=True)
        self.assertEqual([m["id"] for m in stale], ["m1"])
        self.assertIn("boom", reg.last_error)

    def test_fetch_models_filters_visibility(self):
        import io
        from claude_gpt_gateway.upstream import fetch_models
        payload = json.dumps({"models": [
            {"slug": "a", "visibility": "list"},
            {"slug": "b", "visibility": "hidden"},
            {"slug": "c"},  # без visibility — тоже не проходит
        ]}).encode()

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        with mock.patch("claude_gpt_gateway.upstream._opener") as opener:
            opener.return_value.open.return_value = FakeResp(payload)
            result = fetch_models("http://x/v1", "tok")
        self.assertEqual([m["slug"] for m in result], ["a"])


if __name__ == "__main__":
    unittest.main()
