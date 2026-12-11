"""OAuth-авторизация в ChatGPT — своя реализация, два потока:

1. Codex flow (классический, как в Codex CLI):
     authorize https://auth.openai.com/oauth/authorize, client_id app_EMoam...
     token     https://auth.openai.com/oauth/token
     inference chatgpt.com/backend-api/codex/responses

2. SIWC flow — официальный "Sign in with ChatGPT" для open-source клиентов
   (developers.openai.com/siwc/token-sharing-open-source):
     authorize https://auth.openai.com/api/accounts/authorize
               client_id=dynamic_agent_client (первый вход) -> OpenAI выдаёт
               постоянный client_id в callback, его сохраняем и используем дальше
     token     https://auth.openai.com/api/accounts/oauth/token
               resource=https://api.openai.com/v1, refresh_token РОТИРУЕТСЯ
     inference https://api.openai.com/v1/responses (store=false, stream=true)

Оба потока: PKCE S256, state, локальный callback-сервер 127.0.0.1:1455,
авто-refresh access_token по refresh_token за EXPIRY_MARGIN секунд до истечения.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Константы OAuth клиента Codex (публичные, из codex CLI).
AUTH_URL = "https://auth.openai.com/oauth/authorize"
TOKEN_URL = "https://auth.openai.com/oauth/token"
CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
REDIRECT_PORT = 1455
REDIRECT_URI = f"http://localhost:{REDIRECT_PORT}/auth/callback"
SCOPES = "openid email profile offline_access"
REFRESH_SCOPES = "openid profile email"

# Константы официального потока "Sign in with ChatGPT" (SIWC) для
# open-source/локальных клиентов. Документация:
#   developers.openai.com/siwc/token-sharing-open-source/sign-in
#   developers.openai.com/siwc/token-sharing-open-source/models-and-inference
SIWC_AUTH_URL = "https://auth.openai.com/api/accounts/authorize"
SIWC_TOKEN_URL = "https://auth.openai.com/api/accounts/oauth/token"
# Placeholder для ПЕРВОГО входа: OpenAI регистрирует клиента динамически и
# возвращает постоянный client_id в callback. Сохраняем его и используем дальше.
SIWC_BOOTSTRAP_CLIENT_ID = "dynamic_agent_client"
SIWC_SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
SIWC_RESOURCE = "https://api.openai.com/v1"
# Документация требует именно 127.0.0.1 (не localhost), путь /auth/callback.
SIWC_REDIRECT_URI = f"http://127.0.0.1:{REDIRECT_PORT}/auth/callback"
SIWC_AGENT_NAME_HINT = "one-especial-proxy"
SIWC_INFERENCE_BASE_URL = "https://api.openai.com/v1"
SIWC_DIRECT_TOKEN_SCOPE = "chatgpt.tokens.use.direct"
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

# Обновляем токен за 5 минут до истечения.
EXPIRY_MARGIN = 300
REFRESH_TIMEOUT = 30

# Файл состояния SIWC в auth_dir: выданный client_id + стабильный ext_agent_host_id.
SIWC_STATE_FILE = "siwc-client.json"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def generate_pkce() -> tuple[str, str]:
    """(code_verifier, code_challenge) по RFC 7636."""
    verifier = _b64url(secrets.token_bytes(96))
    challenge = _b64url(hashlib.sha256(verifier.encode()).digest())
    return verifier, challenge


def parse_jwt_claims(id_token: str) -> dict:
    """Разбираем payload JWT без проверки подписи (токен получили по TLS от OpenAI)."""
    try:
        parts = id_token.split(".")
        if len(parts) != 3:
            return {}
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        return json.loads(base64.urlsafe_b64decode(payload))
    except Exception:
        return {}


@dataclass
class Credential:
    """Файл credential; базовые имена полей совместимы с Codex/usage-расширением.

    type: "codex" — классический Codex-flow; "siwc" — Sign in with ChatGPT.
    client_id: для siwc — постоянный client_id, выданный OpenAI при регистрации
    (вместо bootstrap-значения dynamic_agent_client). Нужен для refresh.
    """
    type: str = "codex"
    id_token: str = ""
    access_token: str = ""
    refresh_token: str = ""
    account_id: str = ""
    email: str = ""
    plan_type: str = "free"
    expired: str = ""        # RFC3339
    last_refresh: str = ""   # RFC3339
    client_id: str = ""      # только siwc: выданный OpenAI постоянный client_id

    # --- сериализация ---

    def to_json(self) -> dict:
        d = asdict(self)
        if not self.plan_type:
            d.pop("plan_type", None)
        return d

    @classmethod
    def from_json(cls, data: dict) -> "Credential":
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in fields})

    def expires_at(self) -> float:
        if not self.expired:
            return 0.0
        try:
            return datetime.fromisoformat(self.expired.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0

    def needs_refresh(self) -> bool:
        exp = self.expires_at()
        return exp > 0 and time.time() >= exp - EXPIRY_MARGIN


def _now_rfc3339() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, new_url):
        # Never forward OAuth codes or refresh tokens across redirects.
        return None


def _post_form(url: str, data: dict, timeout: int = REFRESH_TIMEOUT) -> dict:
    from .tls import describe_ssl_error, get_context

    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        method="POST",
    )
    # Без системного прокси: для auth.openai.com он может ломать handshake.
    # context= — корневые CA из certifi/SSL_CERT_FILE (python.org на macOS
    # без них падает с CERTIFICATE_VERIFY_FAILED).
    handler = urllib.request.HTTPSHandler(context=get_context())
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), handler, _NoRedirectHandler()
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            raise AuthError(f"OAuth endpoint вернул неожиданный редирект HTTP {exc.code}.") from exc
        raise
    except urllib.error.URLError as exc:
        hint = describe_ssl_error(exc.reason if isinstance(exc.reason, Exception) else exc)
        if hint:
            raise AuthError(hint) from exc
        raise


def _credential_from_token_response(
    token_resp: dict,
    previous: Credential | None = None,
    *,
    cred_type: str = "codex",
    client_id: str = "",
) -> Credential:
    id_token = token_resp.get("id_token", "")
    claims = parse_jwt_claims(id_token)
    auth_claim = claims.get("https://api.openai.com/auth") or {}
    account_id = auth_claim.get("chatgpt_account_id") or claims.get("chatgpt_account_id") or ""
    if cred_type == "siwc" and not account_id:
        # В SIWC id_token идентичность аккаунта — это verified claim "sub".
        account_id = claims.get("sub") or ""
    plan_type = auth_claim.get("chatgpt_plan_type") or claims.get("chatgpt_plan_type") or ""
    email = claims.get("email") or ""
    raw_expires = token_resp.get("expires_in")
    try:
        expires_in = int(raw_expires or 0)
    except (TypeError, ValueError) as exc:
        raise AuthError("Некорректное значение expires_in в ответе токена.") from exc
    cred = Credential(
        type=cred_type,
        id_token=id_token,
        access_token=token_resp.get("access_token", ""),
        # SIWC использует rotating refresh token: если сервер вернул новый —
        # сохраняем его, иначе оставляем прежний.
        refresh_token=token_resp.get("refresh_token", "") or (previous.refresh_token if previous else ""),
        account_id=account_id or (previous.account_id if previous else ""),
        email=email or (previous.email if previous else ""),
        plan_type=plan_type or (previous.plan_type if previous else "free"),
        expired=(
            datetime.fromtimestamp(time.time() + expires_in, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if expires_in > 0
            else (previous.expired if previous else "")
        ),
        last_refresh=_now_rfc3339(),
        client_id=client_id or (previous.client_id if previous else ""),
    )
    if not cred.access_token:
        raise AuthError("В ответе токена нет access_token.")
    return cred


class AuthError(Exception):
    pass


# ---------------------------------------------------------------------------
# Хранилище credential
# ---------------------------------------------------------------------------

def _atomic_write_json(path: str, data: dict) -> None:
    """Publish JSON atomically; secret-bearing files are private from creation."""
    fd, tmp = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=os.path.dirname(path)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            os.fchmod(fh.fileno(), 0o600)
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


@contextmanager
def _file_lock(path: str):
    """POSIX advisory lock shared by independent stores, threads and processes.

    Keep the lock file: unlinking it would let waiters lock different inodes.
    Each transaction opens its own descriptor, so flock also serializes threads.
    """
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


class CredentialStore:
    """Чтение/запись/refresh credential в auth_dir. Межпроцессные блокировки."""

    def __init__(self, auth_dir: str):
        self.auth_dir = auth_dir
        os.makedirs(auth_dir, mode=0o700, exist_ok=True)
        os.chmod(auth_dir, 0o700)

    def _credential_lock_path(self, cred: Credential) -> str:
        # Email/plan (and thus the filename) may change on refresh. Lock the
        # stable account + flow instead. Missing account IDs share a safe scope.
        identity = json.dumps([cred.type, cred.account_id], ensure_ascii=True)
        digest = hashlib.sha256(identity.encode()).hexdigest()
        return os.path.join(self.auth_dir, f".credential-{digest}.lock")

    # --- файлы ---

    def filename_for(self, cred: Credential) -> str:
        email = cred.email.replace("/", "_").replace("@", "_at_") or "account"
        plan = cred.plan_type or "free"
        digest = hashlib.sha256(cred.account_id.encode()).hexdigest()[:16] if cred.account_id else "0" * 16
        prefix = "siwc" if cred.type == "siwc" else "codex"
        return f"{prefix}-{digest}-{email}-{plan}.json"

    # --- состояние SIWC (выданный client_id + ext_agent_host_id) ---

    def _siwc_state_path(self) -> str:
        return os.path.join(self.auth_dir, SIWC_STATE_FILE)

    def get_siwc_state(self) -> dict:
        """Постоянные параметры SIWC-регистрации. ext_agent_host_id создаётся
        один раз и переживает перелогин (формат urn:uuid:<lowercase uuid>,
        как в референсе); client_id появляется после первого входа — OpenAI
        выдаёт его в callback вместо bootstrap-значения dynamic_agent_client."""
        path = self._siwc_state_path()
        with _file_lock(path + ".lock"):
            state: dict = {}
            if os.path.exists(path):
                try:
                    with open(path, encoding="utf-8") as fh:
                        state = json.load(fh)
                except (json.JSONDecodeError, OSError):
                    state = {}
            device = str(state.get("device_id") or "").lower()
            if not _UUID_RE.match(device):
                device = str(uuid.uuid4()).lower()
                state["device_id"] = device
            state["ext_agent_host_id"] = f"urn:uuid:{device}"
            _atomic_write_json(path, state)
            return state

    def save_siwc_state(self, state: dict) -> None:
        path = self._siwc_state_path()
        with _file_lock(path + ".lock"):
            _atomic_write_json(path, state)

    def list_files(self) -> list[str]:
        try:
            return sorted(
                os.path.join(self.auth_dir, f)
                for f in os.listdir(self.auth_dir)
                if f.endswith(".json") and f != SIWC_STATE_FILE
            )
        except FileNotFoundError:
            return []

    def save(self, cred: Credential) -> str:
        with _file_lock(self._credential_lock_path(cred)):
            return self._save_unlocked(cred)

    def _save_unlocked(self, cred: Credential) -> str:
        # Caller holds the credential lock, including throughout refresh.
        path = os.path.join(self.auth_dir, self.filename_for(cred))
        _atomic_write_json(path, cred.to_json())
        return path

    def load(self, path: str) -> Credential:
        # Файл состояния SIWC — не credential.
        if os.path.basename(path) == SIWC_STATE_FILE:
            raise AuthError(f"{path}: не является credential")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("type") not in ("codex", "siwc") or not data.get("access_token"):
            raise AuthError(f"{path}: не является credential шлюза (type codex/siwc)")
        return Credential.from_json(data)

    # --- выбор активного credential ---

    def get_active(self) -> Credential:
        """Возвращает единственный/последний credential; при нескольких — свежайший."""
        files = self.list_files()
        if not files:
            raise AuthError(
                "В auth-каталоге нет credential. Сначала выполни: python3 -m one_especial_proxy login"
            )
        existing: list[tuple[float, str]] = []
        for path in files:
            try:
                existing.append((os.path.getmtime(path), path))
            except FileNotFoundError:
                continue
        if not existing:
            raise AuthError(
                "В auth-каталоге нет credential. Сначала выполни: python3 -m one_especial_proxy login"
            )
        existing.sort(reverse=True)
        return self.load(existing[0][1])

    def get_valid_access_token(self) -> tuple[str, Credential]:
        """Access token, при необходимости обновлённый и сохранённый."""
        while True:
            cred = self.get_active()
            if not cred.needs_refresh():
                return cred.access_token, cred
            lock_path = self._credential_lock_path(cred)
            with _file_lock(lock_path):
                # A server/CLI process may have rotated the refresh token while
                # we waited. Reload under the same lock and hold it until saved.
                cred = self.get_active()
                if self._credential_lock_path(cred) != lock_path:
                    # A different account became active: acquire its lock first.
                    continue
                if not cred.needs_refresh():
                    return cred.access_token, cred
                if not cred.refresh_token:
                    raise AuthError("Access token истёк, а refresh_token отсутствует — нужен повторный login.")
                new_cred = self.refresh(cred)
                self._save_unlocked(new_cred)
                return new_cred.access_token, new_cred

    def refresh(self, cred: Credential) -> Credential:
        """Low-level exchange; get_valid_access_token handles locking and persistence."""
        if cred.type == "siwc":
            return self._refresh_siwc(cred)
        try:
            token_resp = _post_form(TOKEN_URL, {
                "client_id": CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": cred.refresh_token,
                "scope": REFRESH_SCOPES,
            })
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:500]
            raise AuthError(f"Refresh токена не удался (HTTP {exc.code}): {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AuthError(f"Refresh токена: сеть недоступна: {exc}") from exc
        return _credential_from_token_response(token_resp, previous=cred)

    def _refresh_siwc(self, cred: Credential) -> Credential:
        """SIWC refresh: POST auth.openai.com/api/accounts/oauth/token с
        grant_type=refresh_token, ВЫДАННЫМ client_id (не dynamic_agent_client)
        и resource=https://api.openai.com/v1. Refresh token ротируется —
        _credential_from_token_response сохранит новый, если сервер его вернул."""
        client_id = cred.client_id or SIWC_BOOTSTRAP_CLIENT_ID
        try:
            token_resp = _post_form(SIWC_TOKEN_URL, {
                "grant_type": "refresh_token",
                "client_id": client_id,
                "refresh_token": cred.refresh_token,
                "resource": SIWC_RESOURCE,
            })
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:500]
            raise AuthError(
                f"SIWC refresh не удался (HTTP {exc.code}): {body}. "
                "Возможно, refresh_token отозван — выполни login --flow siwc заново."
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AuthError(f"SIWC refresh: сеть недоступна: {exc}") from exc
        # При refresh id_token/scope опциональны, но ротация refresh_token обязательна.
        _validate_siwc_token_response(token_resp, require_id_token=False)
        return _credential_from_token_response(
            token_resp, previous=cred, cred_type="siwc", client_id=cred.client_id
        )


# ---------------------------------------------------------------------------
# Login flow
# ---------------------------------------------------------------------------

class _CallbackHandler(BaseHTTPRequestHandler):
    result: dict = {}
    _lock: threading.Lock
    _done: threading.Event

    def log_message(self, *args):
        pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/auth/callback":
            self.send_response(404)
            self.send_header("content-length", "0")
            self.end_headers()
            return
        qs = urllib.parse.parse_qs(parsed.query)
        payload = {
            "code": (qs.get("code") or [""])[0],
            "state": (qs.get("state") or [""])[0],
            "error": (qs.get("error") or [""])[0],
            # SIWC: при первой регистрации OpenAI возвращает выданный client_id.
            "client_id": (qs.get("client_id") or [""])[0],
        }
        with type(self)._lock:
            if not type(self).result:
                type(self).result = payload
                type(self)._done.set()
        html = (
            "<html><body style='font-family:system-ui;text-align:center;padding:4rem'>"
            "<h2>Вход выполнен</h2><p>Можно закрыть эту вкладку и вернуться в терминал.</p>"
            "</body></html>"
        ).encode()
        self.send_response(200)
        self.send_header("content-type", "text/html; charset=utf-8")
        self.send_header("content-length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)


def _run_callback_server(auth_url: str, state: str, open_browser: bool, timeout: int) -> dict:
    """Поднимает локальный сервер на :1455, открывает браузер, ждёт callback,
    проверяет state. Общий код для codex- и siwc-потоков."""
    done = threading.Event()
    lock = threading.Lock()
    handler = type(
        "Handler",
        (_CallbackHandler,),
        {"result": {}, "_done": done, "_lock": lock},
    )
    try:
        server = ThreadingHTTPServer(("127.0.0.1", REDIRECT_PORT), handler)
    except OSError as exc:
        raise AuthError(
            f"Порт {REDIRECT_PORT} занят ({exc}). Освободи порт или заверши другое приложение, "
            "которое его слушает."
        ) from exc

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"Открываю браузер для входа в ChatGPT...\nЕсли не открылся — перейди вручную:\n{auth_url}")
    if open_browser:
        try:
            webbrowser.open(auth_url)
        except Exception:
            pass

    try:
        if not done.wait(timeout):
            raise AuthError(f"Таймаут {timeout} с: callback так и не пришёл.")
        with lock:
            result = dict(handler.result)
    finally:
        server.shutdown()
        server.server_close()

    if result.get("error"):
        raise AuthError(f"OpenAI вернул ошибку авторизации: {result['error']}")
    if not hmac.compare_digest(result.get("state") or "", state):
        raise AuthError("Несовпадение state — возможная CSRF-подмена, вход отменён.")
    if not result.get("code"):
        raise AuthError("В callback нет кода авторизации.")
    return result


def login(store: CredentialStore, open_browser: bool = True, timeout: int = 300) -> Credential:
    """Полный interactive Codex-flow. Возвращает сохранённый credential."""
    state = secrets.token_urlsafe(24)
    verifier, challenge = generate_pkce()

    params = urllib.parse.urlencode({
        "client_id": CLIENT_ID,
        "response_type": "code",
        "redirect_uri": REDIRECT_URI,
        "scope": SCOPES,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "prompt": "login",
        "id_token_add_organizations": "true",
        "codex_cli_simplified_flow": "true",
    })
    result = _run_callback_server(f"{AUTH_URL}?{params}", state, open_browser, timeout)

    try:
        token_resp = _post_form(TOKEN_URL, {
            "grant_type": "authorization_code",
            "client_id": CLIENT_ID,
            "code": result["code"],
            "redirect_uri": REDIRECT_URI,
            "code_verifier": verifier,
        })
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise AuthError(f"Обмен кода на токены не удался (HTTP {exc.code}): {body}") from exc

    cred = _credential_from_token_response(token_resp)
    path = store.save(cred)
    print(f"Вход выполнен: {cred.email or cred.account_id or '(аккаунт)'} [{cred.plan_type}]")
    print(f"Credential сохранён: {path}")
    return cred


def login_siwc(store: CredentialStore, open_browser: bool = True, timeout: int = 300) -> Credential:
    """Sign in with ChatGPT — официальный OAuth-flow для open-source клиентов.

    Первый вход: client_id=dynamic_agent_client, OpenAI регистрирует приложение
    и возвращает постоянный client_id в callback — сохраняем его в
    siwc-client.json и используем при следующих входах и refresh.
    """
    siwc_state = store.get_siwc_state()
    issued_client_id = siwc_state.get("client_id", "")
    first_time = not issued_client_id
    client_id = issued_client_id or SIWC_BOOTSTRAP_CLIENT_ID

    state = secrets.token_urlsafe(24)
    nonce = secrets.token_urlsafe(24)
    verifier, challenge = generate_pkce()

    params: dict[str, str] = {
        "client_id": client_id,
        "response_type": "code",
        "redirect_uri": SIWC_REDIRECT_URI,
        "scope": SIWC_SCOPES,
        "resource": SIWC_RESOURCE,
        "state": state,
        "nonce": nonce,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "ext_agent_host_id": siwc_state["ext_agent_host_id"],
    }
    if first_time:
        # При динамической регистрации OpenAI просит имя приложения.
        params["agent_name_hint"] = SIWC_AGENT_NAME_HINT

    result = _run_callback_server(f"{SIWC_AUTH_URL}?{urllib.parse.urlencode(params)}",
                                  state, open_browser, timeout)

    # Динамическая регистрация: при первом входе OpenAI ОБЯЗАН вернуть выданный
    # client_id в callback. При повторном — вернуть тот же сохранённый.
    callback_client_id = result.get("client_id", "")
    if first_time:
        if not callback_client_id or callback_client_id == SIWC_BOOTSTRAP_CLIENT_ID:
            raise AuthError(
                "SIWC: callback не содержит выданный client_id — динамическая "
                "регистрация клиента не состоялась. Повтори вход."
            )
        siwc_state["client_id"] = callback_client_id
        store.save_siwc_state(siwc_state)
        print(f"OpenAI выдал постоянный client_id — сохранён в {SIWC_STATE_FILE}.")
    elif callback_client_id and callback_client_id != issued_client_id:
        raise AuthError(
            "SIWC: client_id из callback не совпадает с сохранённой регистрацией."
        )
    effective_client_id = siwc_state.get("client_id") or client_id

    try:
        token_resp = _post_form(SIWC_TOKEN_URL, {
            "grant_type": "authorization_code",
            "client_id": effective_client_id,
            "code": result["code"],
            "redirect_uri": SIWC_REDIRECT_URI,
            "code_verifier": verifier,
            "resource": SIWC_RESOURCE,
        })
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise AuthError(f"SIWC: обмен кода на токены не удался (HTTP {exc.code}): {body}") from exc

    # Валидация ответа обмена: токены обязательны, scope должен содержать
    # chatgpt.tokens.use.direct (без него inference по подписке недоступен).
    _validate_siwc_token_response(token_resp, require_id_token=True)

    # Проверка id_token: nonce (подпись выпущена OpenAI по TLS).
    claims = parse_jwt_claims(token_resp.get("id_token", ""))
    if claims and "nonce" in claims and claims["nonce"] is not None:
        if not isinstance(claims["nonce"], str) or not hmac.compare_digest(claims["nonce"], nonce):
            raise AuthError("SIWC: несовпадение nonce в id_token — вход отменён.")

    cred = _credential_from_token_response(
        token_resp, cred_type="siwc", client_id=effective_client_id
    )
    path = store.save(cred)
    print(f"SIWC-вход выполнен: {cred.email or cred.account_id or '(аккаунт)'} [{cred.plan_type}]")
    print(f"Credential сохранён: {path}")
    print("Inference пойдёт через https://api.openai.com/v1/responses (store=false, stream=true).")
    return cred


def _validate_siwc_token_response(token_resp: dict, *, require_id_token: bool) -> None:
    """Строгая проверка ответа SIWC token endpoint (по референсу)."""
    if not isinstance(token_resp.get("access_token"), str) or not token_resp["access_token"]:
        raise AuthError("SIWC: в ответе токена нет access_token.")
    if not isinstance(token_resp.get("refresh_token"), str) or not token_resp["refresh_token"]:
        raise AuthError("SIWC: в ответе токена нет refresh_token (SIWC требует ротацию).")
    if require_id_token and not token_resp.get("id_token"):
        raise AuthError("SIWC: при первичном обмене кода обязателен id_token.")
    scope = token_resp.get("scope")
    if scope is not None and SIWC_DIRECT_TOKEN_SCOPE not in str(scope).split():
        raise AuthError(
            f"SIWC: выданный grant не содержит {SIWC_DIRECT_TOKEN_SCOPE} — "
            "использование лимитов подписки недоступно."
        )
    expires_in = token_resp.get("expires_in")
    try:
        if int(expires_in or 0) <= 0:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise AuthError("SIWC: в ответе токена нет положительного expires_in.") from exc
