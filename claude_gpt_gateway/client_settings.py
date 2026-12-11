"""Explicit client settings merge and an opt-in SessionStart model-list hook."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

from .auth import _atomic_write_json, _file_lock
from .config import Config
from .model_picker import fetch_picker_catalog, merge_picker, owned_row, settings_path

_CAPABILITIES = "effort,xhigh_effort,max_effort,thinking,adaptive_thinking,interleaved_thinking"
_GATEWAY = str(Path(__file__).resolve().parent.parent / "gateway.py")


def _picker_hook(config: Config, target_path: str | None = None) -> dict:
    return {
        "matcher": "startup|resume",
        "hooks": [{
            "type": "command", "command": sys.executable,
            "args": ["-I", _GATEWAY, "sync-models", "--hook", "--config",
                     str(Path(config.path).expanduser().resolve()), "--settings-path",
                     str(settings_path(target_path).resolve())],
            "timeout": 20, "statusMessage": "Обновление списка GPT-моделей шлюза",
        }],
    }


def _owned_hook(hook: object) -> bool:
    if not isinstance(hook, dict):
        return False
    args = hook.get("args")
    return isinstance(args, list) and all(value in args for value in (_GATEWAY, "sync-models", "--hook"))


def _merge_hooks(result: dict, new_entry: dict | None) -> None:
    if "hooks" not in result and new_entry is None:
        return
    hooks = result.setdefault("hooks", {})
    if not isinstance(hooks, dict) or not isinstance(hooks.get("SessionStart", []), list):
        raise ValueError("Некорректный settings.hooks.SessionStart.")
    kept = []
    for entry in hooks.get("SessionStart", []):
        if not isinstance(entry, dict) or not isinstance(entry.get("hooks", []), list):
            raise ValueError("Некорректный SessionStart hook.")
        remaining = [hook for hook in entry.get("hooks", []) if not _owned_hook(hook)]
        if remaining:
            kept.append({**entry, "hooks": remaining})
    if new_entry is not None:
        kept.append(new_entry)
    if kept:
        hooks["SessionStart"] = kept
    else:
        hooks.pop("SessionStart", None)
    if not hooks:
        result.pop("hooks", None)


def settings_fragment(config: Config, target_path: str | None = None) -> dict:
    config.validate_listener()
    output = config.model_max_output_tokens or config.reasoning_output_tokens or 32000
    timeout_ms = min(config.timeout_seconds * 1000, 2147483647)
    native_discovery = config.claude_code_discovery and not config.sync_model_picker
    env = {
        "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "1" if native_discovery else "0",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(min(output, 128000)),
        "API_TIMEOUT_MS": str(timeout_ms),
        "CLAUDE_STREAM_IDLE_TIMEOUT_MS": str(max(300000, min(timeout_ms, 1800000))),
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(config.client_context_tokens),
    }
    if native_discovery:
        env["CLAUDE_CODE_GATEWAY_MODEL_DISCOVERY_TIMEOUT_MS"] = "15000"
    if config.sync_model_picker:
        # For an unknown GPT ID this removes misleading [1m] selection variants
        # while preserving the explicitly configured custom context override.
        env["CLAUDE_CODE_DISABLE_1M_CONTEXT"] = "1"
    for family in ("OPUS", "SONNET", "HAIKU"):
        env[f"ANTHROPIC_DEFAULT_{family}_MODEL_SUPPORTED_CAPABILITIES"] = _CAPABILITIES
    result = {"env": env, "alwaysThinkingEnabled": True,
              "showThinkingSummaries": True, "autoCompactEnabled": True}
    if config.default_reasoning_effort in ("low", "medium", "high", "xhigh"):
        result["effortLevel"] = config.default_reasoning_effort
    if config.claude_code_discovery or config.sync_model_picker:
        result["modelPicker"] = {"options": [], "replaceBuiltInOptions": config.sync_model_picker}
    if config.sync_model_picker:
        result["hooks"] = {"SessionStart": [_picker_hook(config, target_path)]}
    return result


def prepared_fragment(config: Config, target_path: str | None = None) -> dict:
    fragment = settings_fragment(config, target_path)
    return merge_picker(fragment, fetch_picker_catalog(config), config) if config.sync_model_picker else fragment


def merge_settings(existing: dict, config: Config, target_path: str | None = None) -> dict:
    if not isinstance(existing, dict):
        raise ValueError("Claude Code settings должен быть JSON-объектом.")
    result = copy.deepcopy(existing)
    patch = settings_fragment(config, target_path)
    env = result.setdefault("env", {})
    if not isinstance(env, dict):
        raise ValueError("settings.env должен быть объектом.")
    env.update(patch.pop("env"))
    picker_patch = patch.pop("modelPicker", None)
    if picker_patch is not None:
        picker = result.setdefault("modelPicker", {})
        if not isinstance(picker, dict) or not isinstance(picker.get("options", []), list):
            raise ValueError("Некорректный settings.modelPicker.")
        if config.sync_model_picker:
            picker.setdefault("options", [])  # live rows are merged before publication
        else:
            picker["options"] = [row for row in picker.get("options", []) if not owned_row(row)]
        picker["replaceBuiltInOptions"] = config.sync_model_picker
    hook_patch = patch.pop("hooks", None)
    _merge_hooks(result, hook_patch["SessionStart"][0] if hook_patch else None)
    result.update(patch)
    return result


def apply_client_settings(config: Config, path: str | None = None) -> Path:
    target = settings_path(path)
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"Нужен существующий обычный JSON-файл настроек: {target}")
    catalog = fetch_picker_catalog(config) if config.sync_model_picker else None
    with _file_lock(str(target) + ".gateway.lock"):
        original = target.read_text(encoding="utf-8")
        existing = json.loads(original)
        merged = merge_settings(existing, config, str(target))
        if catalog is not None:
            merged = merge_picker(merged, catalog, config)
        if target.read_text(encoding="utf-8") != original:
            raise ValueError("Настройки изменились одновременно; повтори команду.")
        if merged != existing:
            _atomic_write_json(str(target), merged)
    return target
