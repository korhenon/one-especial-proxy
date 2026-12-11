"""CLI шлюза: python3 -m one_especial_proxy <команда> [--config путь]

Команды:
  serve       — запустить сервер (по умолчанию)
  login       — OAuth-вход в ChatGPT (откроет браузер)
                --flow siwc   (рекомендуется) — официальный "Sign in with ChatGPT"
                              (динамическая регистрация клиента,
                              inference через api.openai.com/v1/responses)
                --flow codex  (по умолчанию) — классический Codex OAuth,
                              inference через chatgpt.com/backend-api/codex
  status      — показать состояние credential и конфигурации (без секретов)
  models      — список разрешённых моделей из конфига (--remote: + живой каталог)
  contexts    — активное окно каждой SIWC-модели (--json: машиночитаемый список)
  clientconfig — фрагмент настроек клиента из config.json; --apply: объединить
                 с ~/.claude/settings.json, не заменяя прочие настройки
  sync-models — обновить GPT-only picker из локального каталога (также SessionStart hook)
  modelpicker — напечатать блок "modelPicker" для ~/.claude/settings.json
  keygen      — сгенерировать и напечатать новый локальный API-ключ
"""

from __future__ import annotations

import argparse
import json
import sys

from . import config as config_module
from .auth import AuthError, CredentialStore, login, login_siwc
from .models_registry import RemoteModelRegistry
from .server import serve


def _cmd_sync_models(cfg: config_module.Config, args: argparse.Namespace) -> int:
    from .model_picker import sync_picker

    try:
        if args.hook and not cfg.sync_model_picker:
            print(json.dumps({"suppressOutput": True}))
            return 0
        target, count, changed = sync_picker(cfg, args.settings_path)
    except (OSError, ValueError) as exc:
        if args.hook:
            print(json.dumps({"suppressOutput": True, "systemMessage": str(exc)}, ensure_ascii=False))
            return 0  # network failure must not prevent a session from starting
        print(f"Не удалось обновить picker: {exc}", file=sys.stderr)
        return 1
    if args.hook:
        print(json.dumps({"suppressOutput": True}))
    else:
        print(f"GPT picker: {count} моделей; {'обновлён' if changed else 'без изменений'}: {target}")
    return 0


def _cmd_clientconfig(cfg: config_module.Config, args: argparse.Namespace) -> int:
    from .client_settings import apply_client_settings, prepared_fragment

    try:
        if args.apply:
            target = apply_client_settings(cfg, args.settings_path)
            print(f"Настройки объединены: {target}")
            print(f"Общий client context: {cfg.client_context_tokens} токенов. Нужен перезапуск Claude Code.")
        else:
            print(json.dumps(prepared_fragment(cfg, args.settings_path), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        print(f"Не удалось применить настройки: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_contexts(cfg: config_module.Config, store: CredentialStore, args: argparse.Namespace) -> int:
    try:
        token, cred = store.get_valid_access_token()
        if cred.type != "siwc":
            raise AuthError("Живые размеры окон доступны после login --flow siwc.")
        registry = RemoteModelRegistry(cfg.siwc_upstream_base_url)
        models = registry.get(token, force=True)
        if registry.last_error:
            raise AuthError(registry.last_error)
    except AuthError as exc:
        print(f"Каталог недоступен: {exc}", file=sys.stderr)
        return 1
    rows = [
        {
            "model": m["id"],
            "display_name": m["display_name"],
            "context_window": m.get("context_window"),
            "max_context_window": m.get("max_context_window"),
            "reasoning_efforts": m.get("supported_reasoning_levels", []),
            "configured_client_context": cfg.client_context_tokens,
        }
        for m in models
        if m.get("supported_in_api") is not False
    ]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print(f"{'MODEL':<24} {'ACTIVE CONTEXT':>15} {'MAX (NOT ACTIVE)':>17}  EFFORTS")
        for row in rows:
            print(
                f"{row['model']:<24} {str(row['context_window'] or 'unknown'):>15} "
                f"{str(row['max_context_window'] or 'unknown'):>17}  {','.join(row['reasoning_efforts'])}"
            )
        print(f"\nclient_context_tokens = {cfg.client_context_tokens} (общее окно Claude Code, не лимит модели)")
        print(f"Измени client_context_tokens в {cfg.path}, затем: gateway.py clientconfig --apply")
        print("MAX (NOT ACTIVE) не включается автоматически. После смены клиентского окна перезапусти Claude Code.")
    return 0


def _cmd_login(store: CredentialStore, args: argparse.Namespace) -> int:
    try:
        if args.flow == "siwc":
            login_siwc(store)
        else:
            login(store)
    except AuthError as exc:
        print(f"Ошибка входа: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_status(cfg: config_module.Config, store: CredentialStore) -> int:
    report: dict = {
        "config_path": cfg.path,
        "listen": f"{cfg.host}:{cfg.port}",
        "upstream": cfg.upstream_base_url,
        "auth_dir": cfg.auth_dir,
        "models": sorted(set(cfg.model_map) | set(cfg.extra_allowed_models)),
        "claude_fallback_model": cfg.claude_fallback_model,
    }
    try:
        cred = store.get_active()
        report["credential"] = {
            "flow": cred.type,
            "email": cred.email,
            "plan": cred.plan_type,
            "account_id_present": bool(cred.account_id),
            "expired": cred.expired,
            "needs_refresh": cred.needs_refresh(),
        }
    except AuthError as exc:
        report["credential_error"] = str(exc)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_models(cfg: config_module.Config, store: CredentialStore, args: argparse.Namespace) -> int:
    allowed = sorted(set(cfg.model_map) | set(cfg.extra_allowed_models))
    for model in allowed:
        target = cfg.model_map.get(model, model)
        suffix = f" -> {target}" if target != model else ""
        print(f"{model}{suffix}")
    if cfg.claude_fallback_model:
        print(f"(claude-* fallback -> {cfg.claude_fallback_model})")
    if not args.remote:
        return 0

    print("\nЖивой каталог аккаунта (SIWC):")
    try:
        access_token, cred = store.get_valid_access_token()
    except AuthError as exc:
        print(f"  нет credential: {exc}", file=sys.stderr)
        return 1
    if cred.type != "siwc":
        print(
            "  активный credential не SIWC — живой каталог доступен только после login --flow siwc.",
            file=sys.stderr,
        )
        return 1
    registry = RemoteModelRegistry(cfg.siwc_upstream_base_url)
    models = registry.get(access_token, force=True)
    if not models:
        print(
            f"  каталог пуст или недоступен: {registry.last_error or 'нет записей visibility=list'}",
            file=sys.stderr,
        )
        return 1
    for m in models:
        label = f" ({m['display_name']})" if m["display_name"] != m["id"] else ""
        configured = "" if m["id"] in allowed else "  <- добавь в model_map/extra_allowed_models, если хочешь псевдоним"
        print(f"  {m['id']}{label}{configured}")
    return 0


def _cmd_modelpicker(cfg: config_module.Config, store: CredentialStore, args: argparse.Namespace) -> int:
    if cfg.sync_model_picker:
        from .client_settings import prepared_fragment

        try:
            print(json.dumps(prepared_fragment(cfg, args.settings_path), ensure_ascii=False, indent=2))
        except (OSError, ValueError) as exc:
            print(f"Не удалось подготовить picker: {exc}", file=sys.stderr)
            return 1
        return 0

    if cfg.claude_code_discovery:
        # Print a MERGE fragment only; never overwrite the user's settings.
        print(json.dumps({
            "env": {
                "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "1",
                "CLAUDE_CODE_GATEWAY_MODEL_DISCOVERY_TIMEOUT_MS": "15000",
            },
            "modelPicker": {"options": [], "replaceBuiltInOptions": False},
        }, ensure_ascii=False, indent=2))
        return 0

    # Legacy static picker (discovery is disabled in the gateway config).
    entries: list[dict] = []
    seen: set[str] = set()
    try:
        access_token, cred = store.get_valid_access_token()
    except AuthError:
        cred = None
        access_token = ""
    if cred is not None and cred.type == "siwc":
        registry = RemoteModelRegistry(cfg.siwc_upstream_base_url)
        for m in registry.get(access_token, force=True):
            if m["id"] in seen:
                continue
            seen.add(m["id"])
            entries.append({
                "model": m["id"],
                "label": m["display_name"],
                "description": "Модель ChatGPT через собственный шлюз (SIWC).",
            })
        if not entries:
            print(f"# Живой каталог недоступен: {registry.last_error or 'пусто'}", file=sys.stderr)
    if not entries:
        print(
            "# siwc-credential не найден — имена из config.json (запусти login --flow siwc для официальных имён).",
            file=sys.stderr,
        )
        for model in sorted(set(cfg.model_map) | set(cfg.extra_allowed_models)):
            if model in seen or model.startswith("claude"):
                continue
            seen.add(model)
            entries.append({
                "model": model,
                "label": model.replace("-", " ").replace(".", " ").title(),
                "description": "Модель через собственный шлюз.",
            })
    if not entries and cfg.default_model:
        entries.append({
            "model": cfg.default_model,
            "label": cfg.default_model.replace("-", " ").replace(".", " ").title(),
            "description": "Модель по умолчанию через собственный шлюз.",
        })
    print(json.dumps({"modelPicker": {
        "replaceBuiltInOptions": True,
        "options": entries,
    }}, ensure_ascii=False, indent=2))
    return 0


def _cmd_serve(cfg: config_module.Config, store: CredentialStore) -> int:
    try:
        store.get_active()
    except AuthError as exc:
        print(f"Предупреждение: {exc}", file=sys.stderr)
        print("Сервер запустится, но запросы будут получать 401 до выполнения login.", file=sys.stderr)
    serve(cfg)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="one_especial_proxy", description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="serve",
        choices=["serve", "login", "status", "models", "contexts", "clientconfig", "sync-models", "modelpicker", "keygen"],
    )
    parser.add_argument("--config", default=None, help="Путь к config.json")
    parser.add_argument(
        "--flow",
        default="codex",
        choices=["codex", "siwc"],
        help="Поток OAuth для команды login (codex | siwc)",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Для models: запросить живой каталог аккаунта (GET api.openai.com/v1/models, siwc-credential)",
    )
    parser.add_argument("--json", action="store_true", help="Для contexts: вывести JSON вместо таблицы")
    parser.add_argument("--apply", action="store_true", help="Для clientconfig: объединить с пользовательскими настройками")
    parser.add_argument("--settings-path", default=None, help="Для clientconfig --apply: другой существующий settings.json")
    parser.add_argument("--hook", action="store_true", help="Для sync-models: неблокирующий SessionStart hook")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.hook and args.command != "sync-models":
        parser.error("--hook используется только с sync-models")
    if args.apply and args.command != "clientconfig":
        parser.error("--apply используется только с clientconfig")

    if args.command == "keygen":
        print(config_module.generate_api_key())
        return 0

    try:
        cfg = config_module.load(args.config)
    except (OSError, ValueError) as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        return 1

    if args.command == "sync-models":
        return _cmd_sync_models(cfg, args)
    if args.command == "clientconfig":
        return _cmd_clientconfig(cfg, args)

    store = CredentialStore(cfg.auth_dir)
    if args.command == "contexts":
        return _cmd_contexts(cfg, store, args)
    if args.command == "login":
        return _cmd_login(store, args)
    if args.command == "status":
        return _cmd_status(cfg, store)
    if args.command == "models":
        return _cmd_models(cfg, store, args)
    if args.command == "modelpicker":
        return _cmd_modelpicker(cfg, store, args)
    return _cmd_serve(cfg, store)


if __name__ == "__main__":
    sys.exit(main())
