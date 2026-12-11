"""HTTP-сервер шлюза: Anthropic Messages API для Claude Code.

Маршруты:
  POST /v1/messages   — основной (stream и non-stream)
  GET  /v1/models     — каталог разрешённых моделей
  GET  /healthz       — диагностика (credential, upstream)
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from . import __version__, upstream
from .auth import AuthError, CredentialStore, SIWC_INFERENCE_BASE_URL
from .config import Config, is_loopback
from .models_registry import RemoteModelRegistry
from .translate_request import RequestTranslator
from .translate_response import StreamTranslator, convert_non_stream, _sse

_LOG_LOCK = threading.Lock()


def _log(config: Config, message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    with _LOG_LOCK:
        print(line, flush=True)
        if config.log_file:
            try:
                with open(config.log_file, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                pass


def session_id_for(payload: dict) -> str:
    """Стабильный prompt_cache_key из metadata.user_id Claude Code (или random)."""
    metadata = payload.get("metadata") or {}
    user_id = metadata.get("user_id") if isinstance(metadata, dict) else None
    if isinstance(user_id, str) and user_id:
        return hashlib.sha256(("one-especial-proxy:" + user_id).encode()).hexdigest()[:32]
    return uuid.uuid4().hex


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"one-especial-proxy/{__version__}"
    config: Config
    store: CredentialStore
    models: RemoteModelRegistry

    def log_message(self, *args):
        pass

    # --- вспомогательное ---

    def _log(self, message: str) -> None:
        _log(self.config, message)

    def _json(self, status: int, payload: dict, *, headers: dict | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        if self.close_connection:
            self.send_header("connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, etype: str, message: str) -> None:
        self._json(status, {"type": "error", "error": {"type": etype, "message": message}})

    def _authorized(self) -> bool:
        keys = self.config.api_keys or []
        if not keys:
            return is_loopback(self.config.host) and is_loopback(self.client_address[0])
        presented = self.headers.get("x-api-key") or ""
        if not presented:
            authorization = self.headers.get("authorization") or ""
            if authorization.lower().startswith("bearer "):
                presented = authorization[7:].strip()
        return any(hmac.compare_digest(presented.encode(), key.encode()) for key in keys)

    # --- GET ---

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/healthz":
            return self._healthz()
        if not self._authorized():
            return self._error(401, "authentication_error", "Неверный локальный API-ключ шлюза.")
        if path == "/v1/models":
            return self._models()
        if path.startswith("/v1/models/"):
            return self._models(unquote(path[len("/v1/models/"):]))
        if path == "/v1/usage":
            return self._usage()
        self._error(404, "not_found_error", f"Маршрут {path} не поддерживается.")

    def _healthz(self) -> None:
        report: dict = {"status": "ok"}
        try:
            cred = self.store.get_active()
            report["credential"] = {
                "flow": cred.type,  # codex | siwc
                "email": cred.email,
                "plan_type": cred.plan_type,
                "expires": cred.expired,
                "needs_refresh": cred.needs_refresh(),
            }
        except AuthError as exc:
            report["status"] = "degraded"
            report["credential_error"] = str(exc)
        self._json(200 if report["status"] == "ok" else 503, report)

    def _models(self, model_id: str | None = None) -> None:
        remote: dict[str, dict] = {}
        try:
            access_token, cred = self.store.get_valid_access_token()
            if cred.type == "siwc":
                remote = {m["id"]: m for m in self.models.get(access_token)
                          if m.get("supported_in_api") is not False}
        except AuthError:
            pass
        names = set(remote) | set(self.config.model_map) | set(self.config.extra_allowed_models)
        if not names and self.config.default_model:
            names.add(self.config.default_model)
        entries: dict[str, dict] = {}
        for name in sorted(names):
            # Do not offer a Claude-branded alias as though it were that model.
            if self.config.claude_code_discovery and name.startswith("claude"):
                continue
            target = self.config.model_map.get(name, name)
            info = remote.get(target) or {}
            label = info.get("display_name") or name
            entry = {"type": "model", "id": name, "display_name": label,
                     "upstream_model": target, "source": "siwc" if info else "config"}
            if info.get("context_window"):
                entry["max_input_tokens"] = info["context_window"]
            limits = [n for n in (info.get("max_output_tokens"), self.config.model_max_output_tokens)
                      if type(n) is int and n > 0]
            if limits:
                entry["max_tokens"] = min(limits)
            for field in ("supported_reasoning_levels", "input_modalities", "supports_parallel_tool_calls"):
                if field in info:
                    entry[field] = info[field]
            window = entry.get("max_input_tokens", "unknown")
            entry["description"] = f"GPT via local gateway; active input window {window}; upstream {target}"
            entries[name] = entry
            if self.config.claude_code_discovery:
                alias = "anthropic/" + name
                entries[alias] = {**entry, "id": alias}
        if model_id is not None:
            if model_id not in entries:
                return self._error(404, "not_found_error", "Модель отсутствует в каталоге шлюза.")
            return self._json(200, entries[model_id])
        rows = list(entries.values())
        query = parse_qs(urlsplit(self.path).query)
        try:
            limit = int(query.get("limit", ["1000"])[0])
            if not 1 <= limit <= 1000:
                raise ValueError
        except ValueError:
            return self._error(400, "invalid_request_error", "limit должен быть от 1 до 1000.")
        after = query.get("after_id", [None])[0]
        if after is not None:
            ids = [row["id"] for row in rows]
            if after not in ids:
                return self._error(400, "invalid_request_error", "Неизвестный after_id.")
            rows = rows[ids.index(after) + 1:]
        page = rows[:limit]
        self._json(200, {"object": "list", "data": page, "has_more": len(rows) > limit,
                         "first_id": page[0]["id"] if page else None,
                         "last_id": page[-1]["id"] if page else None})

    def _usage(self) -> None:
        try:
            access_token, cred = self.store.get_valid_access_token()
        except AuthError as exc:
            self._log(f"GET /v1/usage -> 401 (credential): {exc}")
            return self._error(401, "authentication_error", str(exc))
        try:
            report = upstream.fetch_usage(access_token, cred.account_id)
        except upstream.UpstreamError as exc:
            status, envelope = upstream.map_upstream_error(exc)
            self._log(f"GET /v1/usage -> upstream {exc.status}: {exc.message}")
            return self._json(status, envelope)
        self._json(200, report)

    # --- POST /v1/messages ---

    def _read_body(self) -> bytes | None:
        lengths = self.headers.get_all("content-length") or []
        if self.headers.get("transfer-encoding") or len(lengths) > 1:
            self.close_connection = True
            self._error(400, "invalid_request_error", "Нужен однозначный Content-Length без Transfer-Encoding.")
            return None
        value = lengths[0].strip() if lengths else "0"
        if len(value) > 10 or not value.isascii() or not value.isdigit():
            self.close_connection = True
            self._error(400, "invalid_request_error", "Некорректный Content-Length.")
            return None
        length = int(value)
        if length > 32 * 1024 * 1024:
            self.close_connection = True
            self._error(413, "request_too_large", "Тело запроса превышает 32 MiB.")
            return None
        try:
            self.connection.settimeout(self.config.timeout_seconds)
            raw = self.rfile.read(length)
        except (OSError, TimeoutError):
            self.close_connection = True
            self._error(408, "invalid_request_error", "Не удалось прочитать полное тело запроса.")
            return None
        if len(raw) != length:
            self.close_connection = True
            self._error(400, "invalid_request_error", "Тело запроса оборвано.")
            return None
        return raw

    def do_POST(self):
        path = self.path.split("?")[0]
        if not self._authorized():
            self.close_connection = True  # the rejected body has not been consumed
            return self._error(401, "authentication_error", "Неверный локальный API-ключ шлюза.")
        if path not in ("/v1/messages", "/v1/messages/count_tokens"):
            self.close_connection = True
            return self._error(404, "not_found_error", f"Маршрут {path} не поддерживается.")
        raw = self._read_body()
        if raw is None:
            return
        try:
            payload = json.loads(raw or b"{}")
        except (ValueError, UnicodeDecodeError):
            return self._error(400, "invalid_request_error", "Тело запроса не является валидным JSON.")
        if not isinstance(payload, dict):
            return self._error(400, "invalid_request_error", "Ожидался JSON-объект.")
        if path == "/v1/messages/count_tokens":
            # Approximation only: no compatible GPT tokenizer is bundled.
            return self._json(200, {"input_tokens": max(len(raw) // 4, 1)},
                              headers={"x-gateway-token-counting": "estimate"})

        try:
            access_token, cred = self.store.get_valid_access_token()
        except AuthError as exc:
            self._log(f"POST /v1/messages -> 401 (credential): {exc}")
            return self._error(401, "authentication_error", str(exc))

        requested_model = str(payload.get("model") or self.config.default_model or "")
        # SIWC: slug'и из живого каталога аккаунта разрешены без model_map.
        # Сначала пробуем кэш; если модель не найдена — обновляем каталог и
        # пробуем ещё раз (одна попытка, ошибки upstream не блокируют 400).
        # Refresh on TTL even for previously known models, so new releases and
        # per-model capabilities don't require a config edit/server restart.
        if cred.type == "siwc":
            self.models.get(access_token)
        dynamic_allowed = self.models.slugs() if cred.type == "siwc" else None
        upstream_model, err = self.config.resolve_model(requested_model, dynamic_allowed)
        if err:
            self._log(f"POST /v1/messages model={requested_model} -> 400 (не разрешена)")
            return self._error(400, "invalid_request_error", err)

        translator = RequestTranslator()
        session_id = session_id_for(payload)
        try:
            body = translator.translate(
                payload, upstream_model, session_id,
                siwc=(cred.type == "siwc"), fast_mode=self.config.fast_mode,
                model_info=self.models.metadata(upstream_model) if cred.type == "siwc" else None,
                default_effort=self.config.default_reasoning_effort,
                reasoning_output_tokens=self.config.reasoning_output_tokens,
                max_output_limit=self.config.model_max_output_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"POST /v1/messages -> 400 (translate): {exc}")
            return self._error(400, "invalid_request_error", f"Не удалось транслировать запрос: {exc}")

        want_stream = bool(payload.get("stream"))
        if cred.type == "siwc":
            # Официальный SIWC-поток: api.openai.com/v1/responses, без Codex-заголовков.
            base_url = self.config.siwc_upstream_base_url or SIWC_INFERENCE_BASE_URL
            headers = upstream.build_headers_siwc(access_token, session_id)
        else:
            base_url = self.config.upstream_base_url
            headers = upstream.build_headers(access_token, cred.account_id, upstream_model, session_id)
        self._log(
            f"POST /v1/messages model={requested_model}->{upstream_model} "
            f"stream={want_stream} flow={cred.type} "
            f"effort={body['reasoning']['effort']} "
            f"service_tier={body.get('service_tier', 'auto')} "
            f"max_output_tokens={body.get('max_output_tokens', 'default')}"
        )
        started = time.monotonic()

        try:
            response = upstream.open_stream(base_url, body, headers, self.config.timeout_seconds)
        except upstream.UpstreamError as exc:
            status, envelope = upstream.map_upstream_error(exc)
            if exc.status == 401:
                # Токен мог быть отозван — помечаем для пользователя
                envelope["error"]["message"] += " (возможно, нужен повторный login)"
            self._log(f"POST /v1/messages -> upstream {exc.status}: {exc.body[:200]}")
            if want_stream:
                self.close_connection = True
                self.send_response(status)
                self.send_header("content-type", "text/event-stream")
                self.send_header("transfer-encoding", "chunked")
                self.send_header("connection", "close")
                self.end_headers()
                self._write_chunk(_sse("error", envelope).encode("utf-8"))
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                self._json(status, envelope)
            return

        stream_translator = StreamTranslator(translator.reverse_name_map)

        if want_stream:
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("cache-control", "no-cache")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            try:
                # upstream всегда стримит (body stream=true)
                final_usage = {}
                terminal = "eof"
                for event in upstream.parse_sse_lines(response):
                    for chunk in stream_translator.feed(event):
                        self._write_chunk(chunk.encode("utf-8"))
                    if event["event"] in ("response.completed", "response.incomplete", "response.failed", "error"):
                        terminal = event["event"]
                        final_usage = (event["data"].get("response") or {}).get("usage") or {}
                        break  # don't wait for a socket close after the terminal event
                for chunk in stream_translator.finish():
                    self._write_chunk(chunk.encode("utf-8"))
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                self._log_completion(terminal, final_usage, started)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
                self._log("клиент отключился (отмена)")
            except Exception as exc:  # noqa: BLE001
                self.close_connection = True
                self._log(f"ошибка стрима: {exc}")
                try:
                    self._write_chunk(_sse("error", {
                        "type": "error",
                        "error": {"type": "api_error", "message": f"Сбой трансляции потока: {exc}"},
                    }).encode("utf-8"))
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass
            finally:
                response.close()
        else:
            # Собираем стрим upstream в итоговый Responses JSON
            final_response: dict | None = None
            stream_error: dict | None = None
            terminal = "eof"
            try:
                for event in upstream.parse_sse_lines(response):
                    etype = event.get("event") or ""
                    if etype in ("response.completed", "response.incomplete"):
                        final_response = event["data"].get("response")
                        terminal = etype
                        break
                    if etype == "error":
                        stream_error = event["data"].get("error") or event["data"]
                        break
                    if etype == "response.failed":
                        stream_error = (event["data"].get("response") or {}).get("error") or {"message": "response.failed"}
                        break
            except (upstream.UpstreamError, OSError, http.client.HTTPException) as exc:
                error = exc if isinstance(exc, upstream.UpstreamError) else upstream.UpstreamError(502, f"Обрыв ответа upstream: {exc}")
                status, envelope = upstream.map_upstream_error(error)
                return self._json(status, envelope)
            finally:
                response.close()
            if stream_error is not None:
                if not isinstance(stream_error, dict):
                    stream_error = {"message": str(stream_error)}
                etype = stream_error.get("type") or "api_error"
                return self._json(502, {"type": "error", "error": {
                    "type": "invalid_request_error" if etype in ("invalid_request",) or stream_error.get("code") == "cyber_policy" else etype,
                    "message": str(stream_error.get("message") or etype),
                }})
            if final_response is None:
                return self._json(502, {"type": "error", "error": {"type": "api_error", "message": "Upstream не вернул финальный ответ."}})
            try:
                message = convert_non_stream(final_response, translator.reverse_name_map)
            except upstream.UpstreamError as exc:
                status, envelope = upstream.map_upstream_error(exc)
                return self._json(status, envelope)
            self._json(200, message)
            self._log_completion(terminal, final_response.get("usage") or {}, started)

    def _log_completion(self, terminal: str, usage: dict, started: float) -> None:
        details = usage.get("output_tokens_details") or {}
        self._log(
            f"upstream terminal={terminal} duration_seconds={time.monotonic() - started:.3f} "
            f"input_tokens={usage.get('input_tokens', 'unknown')} "
            f"output_tokens={usage.get('output_tokens', 'unknown')} "
            f"reasoning_tokens={details.get('reasoning_tokens', 'unknown')}"
        )

    def _write_chunk(self, data: bytes) -> None:
        if not data:
            return
        self.wfile.write(b"%x\r\n" % len(data))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()


def serve(config: Config) -> None:
    config.validate_listener()
    store = CredentialStore(config.auth_dir)
    handler_cls = type(
        "BoundHandler",
        (Handler,),
        {
            "config": config,
            "store": store,
            "models": RemoteModelRegistry(
                config.siwc_upstream_base_url, ttl=config.models_cache_ttl_seconds
            ),
        },
    )
    httpd = ThreadingHTTPServer((config.host, config.port), handler_cls)
    httpd.daemon_threads = True
    _log(config, f"one-especial-proxy слушает http://{config.host}:{config.port}")
    _log(config, f"upstream: {config.upstream_base_url}/responses, auth_dir: {config.auth_dir}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
