# one-especial-proxy

Локальный HTTP-шлюз, позволяющий использовать **Claude Code** (VS Code и CLI) поверх вашей подписки **ChatGPT** (OAuth PKCE: официальный *Sign in with ChatGPT* или Codex flow).

Написан на чистом **Python 3.10+ (stdlib)** без обязательных сторонних зависимостей.

```
Claude Code (VS Code / CLI)
   │ Anthropic Messages API (POST /v1/messages, SSE)
   ▼
one-especial-proxy (http://127.0.0.1:8317)
   ├─ 1. Проверка локального API-ключа (api_keys)
   ├─ 2. Разрешение / маппинг модели (model_map + живой каталог SIWC)
   ├─ 3. Автообновление OAuth-токенов (межпроцессный flock + ротация)
   ├─ 4. Трансляция Anthropic Messages ⇄ OpenAI Responses API
   ▼
SIWC (рекомендуется):  POST https://api.openai.com/v1/responses
Codex flow:            POST https://chatgpt.com/backend-api/codex/responses
```

---

## Требования

- **Python 3.10+**
- **macOS / Linux** (на macOS с Python с `python.org` рекомендуется `certifi` для корневых CA-сертификатов)
- **Claude Code** (расширение VS Code или CLI)
- Активная подписка ChatGPT (Plus / Pro / Team)
- **Node.js 18+** (опционально — только для запуска тестов VS Code-расширения)

---

## Быстрый старт (5 шагов)

### 1. Клонирование и установка CA-сертификатов (macOS)

```bash
git clone <URL_РЕПОЗИТОРИЯ> one-especial-proxy
cd one-especial-proxy
```

> [!TIP]
> На macOS Python с `python.org` не использует системные сертификаты, из-за чего OAuth-вход и запросы к OpenAI падают с `CERTIFICATE_VERIFY_FAILED`. Установите `certifi` (или выполните `Install Certificates.command`):
> ```bash
> python3 -m pip install -r requirements.txt
> ```

### 2. Создание локальной конфигурации

Сгенерируйте `config.json` (права `0600`) со случайным локальным API-ключом:

```bash
python3 init_config.py
```

### 3. Вход в ChatGPT (OAuth)

Рекомендуется официальный поток **SIWC** (*Sign in with ChatGPT*):

```bash
python3 gateway.py login --flow siwc
```

Откроется браузер для входа (callback на `http://127.0.0.1:1455/auth/callback`). Токены сохранятся в `auth/` с правами `0600`.

Проверить состояние авторизации и конфигурации:

```bash
python3 gateway.py status
```

> Альтернатива: классический Codex flow — `python3 gateway.py login`. Подробнее о различиях см. в [docs/configuration.md](docs/configuration.md).

### 4. Запуск шлюза и проверка

```bash
./start.sh
curl -s --noproxy '*' http://127.0.0.1:8317/healthz
```

Быстрый smoke-тест модели:

```bash
KEY=$(python3 -c "import json; print(json.load(open('config.json'))['api_keys'][0])")
curl -s --noproxy '*' http://127.0.0.1:8317/v1/messages \
  -H "x-api-key: $KEY" \
  -H "content-type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{"model":"gpt-6.1-sol","max_tokens":64,"messages":[{"role":"user","content":"ping"}]}'
```

Посмотреть список доступных моделей аккаунта:

```bash
python3 gateway.py models --remote
```

### 5. Настройка Claude Code (VS Code / CLI)

1. Примените клиентские настройки Claude Code (объединяет env, `modelPicker` и `SessionStart` hook для автосинхронизации моделей в `~/.claude/settings.json`, сохраняя ваши плагины и права):

   ```bash
   python3 gateway.py clientconfig          # предпросмотр фрагмента
   python3 gateway.py clientconfig --apply  # применить в ~/.claude/settings.json
   ```

2. Добавьте переменные окружения в `settings.json` VS Code (через UI или JSON), указав ваш ключ из `config.json`:

   ```bash
   python3 -c "import json; print(json.load(open('config.json'))['api_keys'][0])"
   ```

   ```jsonc
   {
     "claudeCode.disableLoginPrompt": true,
     "claudeCode.environmentVariables": [
       { "name": "ANTHROPIC_BASE_URL", "value": "http://127.0.0.1:8317" },
       { "name": "ANTHROPIC_AUTH_TOKEN", "value": "<ВАШ_КЛЮЧ_ИЗ_config.json>" },
       { "name": "ANTHROPIC_MODEL", "value": "gpt-6.1-sol" },
       { "name": "ANTHROPIC_DEFAULT_OPUS_MODEL", "value": "gpt-6.1-sol" },
       { "name": "ANTHROPIC_DEFAULT_SONNET_MODEL", "value": "gpt-6.1-sol" },
       { "name": "ANTHROPIC_DEFAULT_HAIKU_MODEL", "value": "gpt-6.1-sol" },
       { "name": "CLAUDE_CODE_SUBAGENT_MODEL", "value": "gpt-6.1-sol" },
       { "name": "CLAUDE_CODE_AUTO_MODE_SERVER", "value": "0" },
       { "name": "CLAUDE_CODE_AUTO_MODE_MODEL", "value": "gpt-6.1-sol" },
       { "name": "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "value": "1" },
       { "name": "NO_PROXY", "value": "127.0.0.1,localhost" }
     ]
   }
   ```

3. Выполните **Developer: Reload Window** в VS Code (или перезапустите Claude Code CLI).

---

## Справочник команд CLI

Запуск через `python3 gateway.py <команда>` или `python3 -m one_especial_proxy <команда>`:

| Команда | Назначение |
| --- | --- |
| `serve` | Запустить HTTP-сервер шлюза (команда по умолчанию) |
| `login [--flow siwc\|codex]` | OAuth PKCE вход в ChatGPT через браузер (`--flow siwc` рекомендуется) |
| `status` | Показать состояние активного credential и конфигурации (без секретов) |
| `models [--remote]` | Список разрешённых моделей из `config.json`; `--remote` добавляет живой каталог SIWC |
| `contexts [--json]` | Таблица активных и максимальных контекстных окон SIWC-моделей |
| `clientconfig [--apply]` | Показать или применить фрагмент настроек в `~/.claude/settings.json` |
| `sync-models [--hook]` | Обновить GPT-only `modelPicker` из запущенного локального шлюза |
| `modelpicker` | Вывести блок `modelPicker` для ручной вставки |
| `keygen` | Сгенерировать новый случайный локальный API-ключ |

Дополнительные скрипты:

- `./start.sh` — идемпотентный запуск в фоне с проверкой `/healthz` (лог в `logs/gateway.log`).
- `./start.sh --foreground` — запуск на переднем плане (для `launchd` / `systemd`).
- `./stop.sh` — остановка процесса шлюза.

---

## Индикатор лимитов в VS Code (опционально)

В каталоге `vscode-usage/` находится локальное расширение **ChatGPT Usage**, которое показывает расход лимитов в строке состояния VS Code через `GET /v1/usage` локального шлюза (не передаёт OAuth-токены в настройки редактора).

Сборка и установка:

```bash
python3 vscode-usage/package_vsix.py
code --install-extension chatgpt-usage-0.1.0.vsix --force
```

Если репозиторий лежит не в `~/one-especial-proxy`, укажите путь к вашему конфигу в настройках VS Code:

```json
"chatgptUsage.gatewayConfigPath": "/путь/к/one-especial-proxy/config.json"
```

> [!NOTE]
> Эндпоинт лимитов ChatGPT (`wham/usage`) принимает только токены **Codex flow** и возвращает `401` для SIWC-токенов. При использовании SIWC расход подписки можно отслеживать на `https://chatgpt.com/settings/usage`.

---

## Автозапуск в macOS (`launchd`, опционально)

Из корня репозитория сгенерируйте и загрузите агент `launchd`:

```bash
mkdir -p logs
sed "s|__GATEWAY_DIR__|$(pwd)|g" local.one-especial-proxy.plist.template > ~/Library/LaunchAgents/local.one-especial-proxy.plist
launchctl load ~/Library/LaunchAgents/local.one-especial-proxy.plist
```

Отключение автозапуска:

```bash
launchctl unload ~/Library/LaunchAgents/local.one-especial-proxy.plist
rm -f ~/Library/LaunchAgents/local.one-especial-proxy.plist
```

---

## Тестирование

```bash
# Python unit- и контрактные тесты (stdlib unittest)
python3 -I -m unittest discover -s tests -v

# Тесты VS Code-расширения (Node.js 18+)
node --test vscode-usage/extension.test.js
```

---

## Диагностика

| Симптом | Причина и решение |
| --- | --- |
| `CERTIFICATE_VERIFY_FAILED` при `login` или запросах | На macOS нет корневых CA у Python: выполните `python3 -m pip install -r requirements.txt` (`certifi`) или `/Applications/Python 3.x/Install Certificates.command`. |
| `401 Неверный локальный API-ключ шлюза` | `ANTHROPIC_AUTH_TOKEN` в настройках клиента не совпадает с `api_keys[0]` в `config.json`. |
| `401 ... (возможно, нужен повторный login)` | Токен отозван или истёк — повторите `python3 gateway.py login --flow siwc`. |
| `SIWC: callback не содержит выданный client_id` | OpenAI не завершил динамическую регистрацию — повторите вход и проверьте активность подписки ChatGPT. |
| `400 Модель '...' не разрешена шлюзом` | Модель отсутствует в `model_map` / `extra_allowed_models` / живом каталоге. Проверьте `python3 gateway.py models --remote`. |
| `Порт 1455 занят` при `login` | Закройте другой OAuth-процесс (например, Codex CLI) на порту `1455`: `lsof -nP -iTCP:1455`. |
| `502 Upstream недоступен` | Проблемы с сетью/VPN или обрыв ответа OpenAI — смотрите `logs/gateway.log`. |
| `/healthz` возвращает `503 degraded` | В `auth/` нет ни одного credential — выполните `python3 gateway.py login --flow siwc`. |

---

## Откат настроек Claude Code

1. Остановите шлюз: `./stop.sh` (и при необходимости `launchctl unload ~/Library/LaunchAgents/local.one-especial-proxy.plist`).
2. Удалите из `settings.json` VS Code блок `claudeCode.environmentVariables` и `claudeCode.disableLoginPrompt`.
3. Удалите блок `modelPicker` и hook `sync-models` из `~/.claude/settings.json`.
4. Перезагрузите окно VS Code (`Developer: Reload Window`).

---

## Документация

- [docs/configuration.md](docs/configuration.md) — подробный разбор параметров `config.json`, OAuth-потоков, reasoning effort, model picker и окон контекста.
- [docs/architecture.md](docs/architecture.md) — HTTP-контракт, правила трансляции API, модель безопасности и структура проекта.
