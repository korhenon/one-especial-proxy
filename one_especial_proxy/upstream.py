"""Клиент ChatGPT Codex backend: POST /responses, SSE-парсинг.

Заголовки соответствуют нативному Codex CLI (референс codex_executor_request.go):
  Authorization: Bearer <access_token>
  Originator: codex-tui
  ChatGPT-Account-Id: <account_id>
  OpenAI-Beta: responses=experimental
"""

from __future__ import annotations

import json
import platform
import urllib.error
import urllib.request

USER_AGENT = "codex-tui/0.154.0 (Mac OS 26.5.2; arm64) iTerm.app/3.6.11 (codex-tui; 0.154.0)"


class UpstreamError(Exception):
    def __init__(self, status: int, message: str, body: str = ""):
        super().__init__(message)
        self.status = status
        self.message = message
        self.body = body


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, new_url):
        # Never forward subscription credentials to an upstream redirect target.
        return None


def _opener() -> urllib.request.OpenerDirector:
    from .tls import get_context

    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=get_context()),
        _NoRedirectHandler(),
    )


def build_headers(access_token: str, account_id: str, model: str, session_id: str = "") -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {access_token}",
        "User-Agent": USER_AGENT,
        "Originator": "codex-tui",
        "OpenAI-Beta": "responses=experimental",
        "Connection": "Keep-Alive",
    }
    if account_id:
        headers["ChatGPT-Account-Id"] = account_id
    if session_id:
        headers["Session-Id"] = session_id
        headers["X-Client-Request-Id"] = session_id
    headers["X-Codex-Routing-Hint"] = f"model={model}"
    return headers


SIWC_USER_AGENT = (
    f"one-especial-proxy ({platform.system().lower() or 'unknown'}; "
    f"{platform.machine().lower() or 'unknown'})"
)


def build_headers_siwc(access_token: str, session_id: str = "") -> dict[str, str]:
    """Заголовки для SIWC-потока (api.openai.com/v1/responses).

    Официальная документация требует минимум Authorization: Bearer + Content-Type.
    Codex-заголовки (Originator, ChatGPT-Account-Id, OpenAI-Beta, X-Codex-*)
    на этом пути НЕ отправляются. session_id уходит как заголовок session_id +
    X-Client-Request-Id (по образцу референса, без Codex-нейминга)."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {access_token}",
        "User-Agent": SIWC_USER_AGENT,
        "Connection": "Keep-Alive",
    }
    if session_id:
        headers["session_id"] = session_id
        headers["X-Client-Request-Id"] = session_id
    return headers


def open_stream(base_url: str, body: dict, headers: dict, timeout: int) -> "urllib.response.addinfourl":
    """Открывает SSE-поток. Бросает UpstreamError при HTTP-ошибке."""
    url = base_url.rstrip("/") + "/responses"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        return _opener().open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")[:4000]
        status = 502 if 300 <= exc.code < 400 else exc.code
        raise UpstreamError(status, f"Upstream HTTP {exc.code}", raw) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        from .tls import describe_ssl_error

        reason = exc.reason if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, Exception) else exc
        message = describe_ssl_error(reason) or f"Upstream недоступен: {exc}"
        raise UpstreamError(502, message) from exc


def fetch_models(base_url: str, access_token: str, timeout: int = 30) -> list[dict]:
    """GET <base>/models — официальный каталог моделей аккаунта (SIWC).

    Возвращает только записи с visibility == "list" (правило из документации
    developers.openai.com/siwc: имя для inference — поле slug)."""
    url = base_url.rstrip("/") + "/models"
    request = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    })
    try:
        with _opener().open(request, timeout=timeout) as resp:
            raw = resp.read(5_000_001)
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", "replace")[:2000]
        status = 502 if 300 <= exc.code < 400 else exc.code
        raise UpstreamError(status, f"GET /models HTTP {exc.code}", raw_err) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        from .tls import describe_ssl_error

        reason = exc.reason if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, Exception) else exc
        message = describe_ssl_error(reason) or f"GET /models: upstream недоступен: {exc}"
        raise UpstreamError(502, message) from exc

    if len(raw) > 5_000_000:
        raise UpstreamError(502, "Ответ GET /models превышает допустимый размер.")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UpstreamError(502, "GET /models вернул невалидный JSON.") from exc
    if not isinstance(data, dict):
        raise UpstreamError(502, "Ответ GET /models должен быть JSON-объектом.")
    models = data.get("models") or data.get("data") or []
    if not isinstance(models, list):
        raise UpstreamError(502, "Ответ GET /models содержит некорректный список моделей.")
    return [
        m for m in models
        if isinstance(m, dict) and m.get("visibility") == "list"
    ]


def _normalize_usage(data: dict) -> dict:
    rate_limit = data.get("rate_limit")
    if not isinstance(rate_limit, dict):
        raise UpstreamError(502, "Ответ ChatGPT usage не содержит rate_limit.")

    windows = {}
    for name in ("primary_window", "secondary_window"):
        window = rate_limit.get(name)
        if not isinstance(window, dict):
            continue
        used_percent = window.get("used_percent")
        window_seconds = window.get("limit_window_seconds")
        if (
            isinstance(used_percent, (int, float))
            and not isinstance(used_percent, bool)
            and isinstance(window_seconds, int)
            and not isinstance(window_seconds, bool)
            and window_seconds > 0
        ):
            windows[name] = {
                "used_percent": max(0, min(100, used_percent)),
                "limit_window_seconds": window_seconds,
                "reset_at": window.get("reset_at"),
            }
    if not windows:
        raise UpstreamError(502, "Ответ ChatGPT usage не содержит окон лимитов.")

    return {
        "plan_type": data.get("plan_type"),
        "limit_reached": bool(rate_limit.get("limit_reached", False)),
        **windows,
    }


def fetch_usage(access_token: str, account_id: str = "", timeout: int = 15) -> dict:
    """Запрашивает лимиты ChatGPT, не передавая credential за пределы chatgpt.com."""
    from .tls import describe_ssl_error

    url = "https://chatgpt.com/backend-api/wham/usage"
    request = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
        "Originator": "codex-tui",
        **({"ChatGPT-Account-Id": account_id} if account_id else {}),
    })

    try:
        with _opener().open(request, timeout=timeout) as response:
            raw = response.read(1_000_001)
    except urllib.error.HTTPError as exc:
        status = 502 if 300 <= exc.code < 400 else exc.code
        raise UpstreamError(status, f"ChatGPT usage HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = exc.reason if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, Exception) else exc
        message = describe_ssl_error(reason) or f"ChatGPT usage недоступен: {exc}"
        raise UpstreamError(502, message) from exc

    if len(raw) > 1_000_000:
        raise UpstreamError(502, "Ответ ChatGPT usage превышает допустимый размер.")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UpstreamError(502, "ChatGPT usage вернул невалидный JSON.") from exc
    if not isinstance(data, dict):
        raise UpstreamError(502, "Ответ ChatGPT usage должен быть JSON-объектом.")
    return _normalize_usage(data)


def parse_sse_lines(response) -> "generator[dict, None, None]":
    """Ленивый парсер SSE: yield {"event": <name>, "data": <parsed json>}."""
    event_name = ""
    data_lines: list[str] = []
    while True:
        raw = response.readline()
        try:
            line = raw.decode("utf-8").rstrip("\r\n") if raw else ""
        except UnicodeDecodeError as exc:
            raise UpstreamError(502, "Upstream SSE содержит невалидный UTF-8.") from exc
        if line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines = []
                name = event_name
                event_name = ""
                if payload != "[DONE]":
                    try:
                        parsed = json.loads(payload)
                    except ValueError as exc:
                        raise UpstreamError(502, "Upstream SSE содержит невалидный JSON.") from exc
                    if not isinstance(parsed, dict):
                        raise UpstreamError(502, "Upstream SSE data должен быть объектом.")
                    # Responses streams commonly omit event: and put the name
                    # only in the JSON type field. SSE's default is 'message'.
                    if name in ("", "message"):
                        name = parsed.get("type") or "message"
                    if not isinstance(name, str):
                        raise UpstreamError(502, "Некорректный тип события upstream SSE.")
                    yield {"event": name, "data": parsed}
            else:
                event_name = ""
            if not raw:
                break
            continue
        if line.startswith(":"):
            continue  # keep-alive комментарий
        if line.startswith("event:"):
            event_name = line[len("event:"):].strip()
        elif line.startswith("data:"):
            value = line[len("data:"):]
            data_lines.append(value[1:] if value.startswith(" ") else value)


def map_upstream_error(exc: UpstreamError) -> tuple[int, dict]:
    """HTTP-ошибка upstream -> (status, Anthropic error envelope)."""
    status = exc.status
    if status == 429:
        etype = "rate_limit_error"
    elif status in (529,):
        etype = "overloaded_error"
    elif status in (401, 403):
        etype = "authentication_error"
    elif 400 <= status < 500:
        etype = "invalid_request_error"
    else:
        etype = "api_error"
    message = exc.message
    try:
        parsed = json.loads(exc.body)
        if isinstance(parsed, dict):
            inner = parsed.get("error")
            if isinstance(inner, dict):
                message = inner.get("message") or message
                if inner.get("type"):
                    etype = inner["type"]
            elif isinstance(inner, str) and inner:
                message = inner
            elif isinstance(parsed.get("detail"), str):
                message = parsed["detail"]
    except (json.JSONDecodeError, AttributeError):
        if exc.body:
            message = f"{message}: {exc.body[:300]}"
    return status, {"type": "error", "error": {"type": etype, "message": message}}
