"""Загрузка и валидация конфигурации шлюза."""

from __future__ import annotations

import ipaddress
import json
import os
import secrets
from dataclasses import dataclass, field

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(REPO_ROOT, "config.json")

DEFAULTS = {
    "host": "127.0.0.1",
    "port": 8317,
    # Ключи, с которыми Claude Code обращается к шлюзу (ANTHROPIC_AUTH_TOKEN).
    # Пустой список = принимать любой (только для 127.0.0.1).
    "api_keys": [],
    "auth_dir": "auth",
    "upstream_base_url": "https://chatgpt.com/backend-api/codex",
    # Override для SIWC-потока (обычно не трогать: api.openai.com/v1).
    "siwc_upstream_base_url": "",
    # Включает OpenAI Fast для SIWC-запросов.
    "fast_mode": False,
    # Карта моделей: имя из Claude Code -> реальный GPT model ID.
    # Любые неизвестные claude-* уходят в claude_fallback_model.
    "model_map": {},
    "extra_allowed_models": [],
    "claude_fallback_model": "",
    # false -> пропускать неразрешённые модели как есть вместо 400.
    "strict_models": True,
    "default_model": "",
    "timeout_seconds": 600,
    # Opt-in extra room for explicitly requested high/xhigh/max reasoning.
    # Includes hidden reasoning AND the visible answer, never unlimited.
    "reasoning_output_tokens": 0,
    "default_reasoning_effort": "",
    "model_max_output_tokens": 0,
    "models_cache_ttl_seconds": 600,
    # Transparent anthropic/<upstream-id> aliases for Claude Code's name filter.
    "claude_code_discovery": False,
    # Global client context window override for unknown model IDs.
    "client_context_tokens": 272000,
    # Curate a GPT-only picker from the gateway on each new Claude Code session.
    "sync_model_picker": False,
    "log_file": "",
    "debug": False,
}


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 8317
    api_keys: list[str] = field(default_factory=list)
    auth_dir: str = ""
    upstream_base_url: str = "https://chatgpt.com/backend-api/codex"
    siwc_upstream_base_url: str = ""
    fast_mode: bool = False
    model_map: dict[str, str] = field(default_factory=dict)
    extra_allowed_models: list[str] = field(default_factory=list)
    claude_fallback_model: str = ""
    strict_models: bool = True
    default_model: str = ""
    timeout_seconds: int = 600
    reasoning_output_tokens: int = 0
    default_reasoning_effort: str = ""
    model_max_output_tokens: int = 0
    models_cache_ttl_seconds: int = 600
    claude_code_discovery: bool = False
    client_context_tokens: int = 272000
    sync_model_picker: bool = False
    log_file: str = ""
    debug: bool = False
    path: str = DEFAULT_PATH

    def validate_listener(self) -> None:
        if not isinstance(self.host, str):
            raise ValueError("host должен быть строкой.")
        if type(self.port) is not int or not 0 <= self.port <= 65535:
            raise ValueError("port должен быть целым числом от 0 до 65535.")
        if not isinstance(self.api_keys, list) or any(
            not isinstance(key, str) or not key.strip() for key in self.api_keys
        ):
            raise ValueError("api_keys должен быть списком непустых строк.")
        if not self.api_keys and not is_loopback(self.host):
            raise ValueError("Для прослушивания вне loopback необходимо задать api_keys.")
        for flag in ("fast_mode", "strict_models", "claude_code_discovery", "sync_model_picker", "debug"):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"{flag} должен быть boolean.")
        if not isinstance(self.model_map, dict) or any(
            not isinstance(k, str) or not isinstance(v, str)
            for k, v in self.model_map.items()
        ):
            raise ValueError("model_map должен быть объектом со строковыми ключами и значениями.")
        if not isinstance(self.extra_allowed_models, list) or any(
            not isinstance(item, str) for item in self.extra_allowed_models
        ):
            raise ValueError("extra_allowed_models должен быть списком строк.")
        if type(self.client_context_tokens) is not int or not 100000 <= self.client_context_tokens <= 10000000:
            raise ValueError("client_context_tokens должен быть целым числом от 100000 до 10000000.")
        for name in ("reasoning_output_tokens", "model_max_output_tokens", "models_cache_ttl_seconds"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} должен быть неотрицательным целым числом.")
        if self.default_reasoning_effort not in ("", "none", "minimal", "low", "medium", "high", "xhigh", "max"):
            raise ValueError("Некорректный default_reasoning_effort.")
        if type(self.timeout_seconds) is not int or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds должен быть положительным целым числом.")

    def resolve_model(
        self, requested: str, dynamic_allowed: "set[str] | None" = None
    ) -> tuple[str, str | None]:
        """Возвращает (upstream_model, error). error != None -> отказать 400.

        dynamic_allowed — slug'и из живого каталога аккаунта (SIWC
        GET /v1/models, visibility == "list"): разрешаются наравне с конфигом.
        """
        if not requested:
            requested = self.default_model
        # Namespaced IDs are only discovery aliases, never an auth/allowlist
        # bypass and never a claim that the upstream model is Claude.
        if self.claude_code_discovery and requested.startswith("anthropic/"):
            requested = requested[len("anthropic/"):]
        if requested in self.model_map:
            return self.model_map[requested], None
        if requested in self.extra_allowed_models:
            return requested, None
        if dynamic_allowed and requested in dynamic_allowed:
            return requested, None
        if requested.startswith("claude") and self.claude_fallback_model:
            return self.claude_fallback_model, None
        if not self.strict_models:
            return requested, None
        allowed = sorted(set(self.model_map) | set(self.extra_allowed_models) | (dynamic_allowed or set()))
        return "", (
            f"Модель '{requested}' не разрешена шлюзом. Допустимые: {', '.join(allowed) or '(пусто)'}."
        )


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


def _resolve_path(base_dir: str, value: str) -> str:
    expanded = os.path.expanduser(value)
    return expanded if os.path.isabs(expanded) else os.path.normpath(os.path.join(base_dir, expanded))


def load(path: str | None = None) -> Config:
    path = os.path.expanduser(path) if path else DEFAULT_PATH
    raw = dict(DEFAULTS)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                user = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: некорректный JSON ({exc})") from exc
        if not isinstance(user, dict):
            raise ValueError(f"{path}: ожидался JSON-объект")
        raw.update(user)
    cfg = Config(**{k: v for k, v in raw.items() if k in Config.__dataclass_fields__})
    cfg.path = path
    cfg.validate_listener()
    config_dir = os.path.dirname(os.path.abspath(path))
    cfg.auth_dir = _resolve_path(config_dir, cfg.auth_dir or "auth")
    if cfg.log_file:
        cfg.log_file = _resolve_path(config_dir, cfg.log_file)
        os.makedirs(os.path.dirname(cfg.log_file) or ".", exist_ok=True)
    os.makedirs(cfg.auth_dir, mode=0o700, exist_ok=True)
    os.chmod(cfg.auth_dir, 0o700)
    return cfg


def generate_api_key() -> str:
    return secrets.token_urlsafe(32)
