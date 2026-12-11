"""GPT-only Claude Code picker, refreshed explicitly or by a SessionStart hook."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

from .auth import _atomic_write_json, _file_lock
from .config import Config, is_loopback

MANAGED_DESCRIPTION_PREFIX = "[gateway] "
LEGACY_MODELS = {"gpt-6.1-sol", "gpt-6-astra", "gpt-6.1-terra", "gpt-6-luna"}


def settings_path(path: str | None = None) -> Path:
    return Path(path).expanduser() if path else Path(
        os.environ.get("CLAUDE_CONFIG_DIR", "~/.claude")
    ).expanduser() / "settings.json"


def owned_row(row: object) -> bool:
    return isinstance(row, dict) and (
        str(row.get("description", "")).startswith(MANAGED_DESCRIPTION_PREFIX)
        or (row.get("model") in LEGACY_MODELS and "собственный шлюз" in str(row.get("description", "")))
    )


def fetch_picker_catalog(config: Config) -> list[dict]:
    if config.host in ("0.0.0.0", "localhost"):
        host = "127.0.0.1"
    elif config.host == "::":
        host = "[::1]"
    elif is_loopback(config.host):
        host = f"[{config.host}]" if ":" in config.host else config.host
    else:
        raise ValueError("Синхронизация picker обращается только к локальному шлюзу.")
    headers = {"Accept": "application/json"}
    if config.api_keys:
        headers["x-api-key"] = config.api_keys[0]
    request = urllib.request.Request(f"http://{host}:{config.port}/v1/models?limit=1000", headers=headers)

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, response_headers, new_url):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=10) as response:
            raw = response.read(1_000_001)
        if len(raw) > 1_000_000:
            raise ValueError("Каталог моделей слишком большой.")
        data = json.loads(raw)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ValueError("Не удалось получить каталог локального шлюза; прежний список сохранён.") from exc
    rows = data.get("data") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("Шлюз вернул пустой/невалидный каталог; прежний список сохранён.")
    if all(isinstance(row, dict) and row.get("source") == "config" for row in rows):
        raise ValueError("Живой каталог недоступен; прежний список сохранён.")
    return rows


def picker_rows(catalog: list[dict], config: Config) -> list[dict]:
    unique = {}
    for source in catalog:
        if not isinstance(source, dict) or source.get("supported_in_api") is False:
            continue
        model = source.get("upstream_model") or source.get("id")
        if not isinstance(model, str):
            continue
        if model.startswith("anthropic/"):
            model = model[len("anthropic/"):]
        if not model or len(model) > 256 or any(char.isspace() for char in model) or model.startswith("claude"):
            continue
        label = source.get("display_name") or model
        if not isinstance(label, str):
            label = model
        window = source.get("max_input_tokens") or source.get("context_window")
        window_text = f"Окно каталога: {window:,} токенов · " if type(window) is int and window > 0 else ""
        unique.setdefault(model, {"model": model, "label": label,
                                  "description": MANAGED_DESCRIPTION_PREFIX + window_text + "локальный GPT-шлюз"})
    if not unique:
        raise ValueError("В каталоге нет поддерживаемых моделей; прежний список сохранён.")

    def order(row):
        match = re.match(r"gpt-(\d+)(?:\.(\d+))?", row["model"])
        version = tuple(int(v or 0) for v in match.groups()) if match else (0, 0)
        return (row["model"] != config.default_model, -version[0], -version[1], row["model"])

    return sorted(unique.values(), key=order)


def merge_picker(existing: dict, catalog: list[dict], config: Config) -> dict:
    if not isinstance(existing, dict):
        raise ValueError("Настройки должны быть JSON-объектом.")
    result = copy.deepcopy(existing)
    picker = result.setdefault("modelPicker", {})
    if not isinstance(picker, dict) or not isinstance(picker.get("options", []), list):
        raise ValueError("Некорректный settings.modelPicker.")
    custom = [row for row in picker.get("options", []) if not owned_row(row)]
    custom_by_id = {row.get("model"): row for row in custom if isinstance(row, dict)}
    generated = picker_rows(catalog, config)
    # A genuinely user-authored favorite may customize a label; retain it once.
    options = [custom_by_id.get(row["model"], row) for row in generated]
    seen = {row["model"] for row in options}
    for row in custom:
        if isinstance(row, dict) and row.get("model") not in seen:
            options.append(row)
            seen.add(row.get("model"))
    picker.update(options=options, replaceBuiltInOptions=True)
    return result


def sync_picker(config: Config, path: str | None = None) -> tuple[Path, int, bool]:
    target = settings_path(path)
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"Нужен существующий обычный файл настроек: {target}")
    catalog = fetch_picker_catalog(config)
    count = len(picker_rows(catalog, config))
    with _file_lock(str(target) + ".gateway.lock"):
        original = target.read_text(encoding="utf-8")
        existing = json.loads(original)
        merged = merge_picker(existing, catalog, config)
        changed = merged != existing
        if changed:
            if target.read_text(encoding="utf-8") != original:
                raise ValueError("Настройки изменились одновременно; повтори команду.")
            _atomic_write_json(str(target), merged)
    return target, count, changed
