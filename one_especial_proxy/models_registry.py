"""Динамический каталог моделей аккаунта через официальный SIWC endpoint.

GET https://api.openai.com/v1/models с Bearer siwc-токеном; фильтрация по
visibility == "list" (upstream.fetch_models). Результат кэшируется на TTL,
чтобы не дёргать upstream на каждый запрос Claude Code.

Используется двумя местами:
  * server /v1/models      — отдаёт config-список + реальные slug'и аккаунта;
  * resolve_model          — slug'и из каталога разрешены даже без model_map.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import threading
import time

from . import upstream
from .auth import SIWC_INFERENCE_BASE_URL

DEFAULT_TTL = 600  # 10 минут
FAILED_REFRESH_BACKOFF = 30  # секунд до повторной попытки после ошибки

_NUMERIC_FIELDS = ("context_window", "max_context_window", "max_output_tokens")
_CAPABILITY_FIELDS = (
    "supports_parallel_tool_calls",
    "supports_reasoning_summaries",
    "supports_reasoning_summary_parameter",
    "supports_search_tool",
    "supported_in_api",
)


def _normalize_model(model: dict) -> dict | None:
    """Keep only public metadata with validated types, never upstream prompts."""
    slug = model.get("slug") or model.get("id")
    if not isinstance(slug, str) or not slug.strip():
        return None
    slug = slug.strip()
    display_name = model.get("display_name")
    row = {
        "id": slug,
        "display_name": display_name if isinstance(display_name, str) and display_name else slug,
    }
    if isinstance(model.get("description"), str):
        row["description"] = model["description"]
    for field in _NUMERIC_FIELDS:
        value = model.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            row[field] = value
    # max_context_window is a separate ceiling, NOT the active context_window.
    # In particular, neither context_window nor max_output_tokens is inferred.
    for field in _CAPABILITY_FIELDS:
        if isinstance(model.get(field), bool):
            row[field] = model[field]
    for field in ("supported_reasoning_levels", "input_modalities"):
        values = model.get(field)
        if not isinstance(values, list):
            continue
        normalized = []
        for value in values:
            if field == "supported_reasoning_levels" and isinstance(value, dict):
                value = value.get("effort")
            if isinstance(value, str) and value.strip():
                value = value.strip().lower()
                if value not in normalized:
                    normalized.append(value)
        row[field] = normalized
    default_reasoning = model.get("default_reasoning_level")
    if isinstance(default_reasoning, str) and default_reasoning.strip():
        row["default_reasoning_level"] = default_reasoning.strip().lower()
    return row


class RemoteModelRegistry:
    """Потокобезопасный TTL-кэш каталога одного SIWC-токена (хранится лишь digest).

    get() обновляет каталог лениво или принудительно. Ошибка сохраняет последний
    успешный кэш только того же токена и откладывает повторную попытку; force=True
    обходит TTL и задержку. Смена токена сразу сбрасывает предыдущий каталог.
    """

    def __init__(self, base_url: str = "", ttl: int = DEFAULT_TTL):
        self.base_url = base_url or SIWC_INFERENCE_BASE_URL
        self.ttl = ttl
        self._lock = threading.Lock()
        self._models: list[dict] = []
        self._token_digest: bytes | None = None
        self._fetched_at: float | None = None
        self._retry_at: float = 0.0
        self._last_error: str = ""

    # --- публичное API ---

    def get(self, access_token: str, *, force: bool = False) -> list[dict]:
        """Return isolated rows with id/display_name and optional public metadata.

        Numeric keys: context_window, max_context_window, max_output_tokens (only
        explicit positive integers). Other optional keys: description,
        supported_reasoning_levels (list of effort strings), default_reasoning_level,
        input_modalities (list of strings), and the booleans in _CAPABILITY_FIELDS.
        """
        token_digest = hashlib.sha256(access_token.encode("utf-8")).digest()
        # Hold one lock through fetch and publication so concurrent expired reads
        # share a refresh, including failed refreshes and empty catalogs.
        with self._lock:
            if token_digest != self._token_digest:
                self._token_digest = token_digest
                self._models = []
                self._fetched_at = None
                self._retry_at = 0.0
                self._last_error = ""
            now = time.monotonic()
            fresh = self._fetched_at is not None and (now - self._fetched_at) < self.ttl
            if not force and (fresh or now < self._retry_at):
                return deepcopy(self._models)
            try:
                raw = upstream.fetch_models(self.base_url, access_token)
                if not isinstance(raw, list):
                    raise ValueError("GET /models returned an invalid catalog")
                models = []
                for model in raw:
                    if isinstance(model, dict):
                        row = _normalize_model(model)
                        if row is not None:
                            models.append(row)
            except (upstream.UpstreamError, ValueError) as exc:
                if isinstance(exc, upstream.UpstreamError):
                    self._last_error = f"{exc.message}: {exc.body[:200]}" if exc.body else exc.message
                else:
                    self._last_error = str(exc)
                self._retry_at = time.monotonic() + FAILED_REFRESH_BACKOFF
                return deepcopy(self._models)
            self._models = models
            self._fetched_at = time.monotonic()
            self._retry_at = 0.0
            self._last_error = ""
            return deepcopy(self._models)

    def slugs(self) -> set[str]:
        """Множество slug'ов из текущего кэша (без upstream-запроса)."""
        with self._lock:
            return {model["id"] for model in self._models}

    def metadata(self, model_id: str) -> dict | None:
        """Return an isolated cached row, or None; never fetch or refresh here."""
        with self._lock:
            for model in self._models:
                if model["id"] == model_id:
                    return deepcopy(model)
            return None

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error
