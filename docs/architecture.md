# Архитектура, протокол и безопасность

## Структура проекта

```
one-especial-proxy/
├── gateway.py                        # Точка входа CLI
├── init_config.py                    # Безопасный генератор config.json (0600)
├── config.example.json               # Шаблон конфигурации
├── claude-code.gateway-settings.example.json  # Пример фрагмента ~/.claude/settings.json
├── local.one-especial-proxy.plist.template    # Шаблон автозапуска launchd для macOS
├── start.sh / stop.sh                # Портативные скрипты запуска/остановки
├── pyproject.toml / requirements.txt # Метаданные пакета и опциональный certifi
├── one_especial_proxy/
│   ├── __main__.py                   # CLI-команды (serve, login, status, models, ...)
│   ├── config.py                     # Загрузка и строгая валидация config.json
│   ├── auth.py                       # OAuth PKCE (SIWC и Codex), блокировки и refresh
│   ├── models_registry.py            # Потокобезопасный TTL-кэш каталога SIWC
│   ├── translate_request.py          # Anthropic Messages API -> OpenAI Responses API
│   ├── translate_response.py         # OpenAI Responses SSE -> Anthropic SSE / JSON
│   ├── upstream.py                   # HTTP-клиент OpenAI/ChatGPT, SSE-парсер, маппинг ошибок
│   ├── server.py                     # ThreadingHTTPServer и маршрутизация
│   ├── client_settings.py            # Атомарное слияние настроек ~/.claude/settings.json
│   ├── model_picker.py               # Генерация и синхронизация GPT-only modelPicker
│   └── tls.py                        # Общий SSLContext (certifi / SSL_CERT_FILE)
├── vscode-usage/                     # Исходники и тесты расширения VS Code ChatGPT Usage
├── docs/                             # Документация
└── tests/                            # Unit-, контрактные и интеграционные тесты
```

---

## Локальный HTTP API

Шлюз реализует совместимые с Anthropic клиентом маршруты:

| Маршрут | Метод | Описание |
| --- | --- | --- |
| `/healthz` | `GET` | Статус шлюза и активного credential (`200 ok` или `503 degraded`). Авторизация не требуется. |
| `/v1/messages` | `POST` | Основной эндпоинт генерации. Поддерживает `stream: true` (SSE) и `stream: false` (JSON). |
| `/v1/messages/count_tokens` | `POST` | Локальная приблизительная оценка токенов (~4 байта/токен, заголовок `x-gateway-token-counting: estimate`). |
| `/v1/models` | `GET` | Список моделей (живой каталог SIWC + `model_map` + `extra_allowed_models`) с пагинацией `limit`/`after_id`. |
| `/v1/models/{id}` | `GET` | Метаданные конкретной модели (включая `max_input_tokens`, `max_tokens`, `supported_reasoning_levels`). |
| `/v1/usage` | `GET` | Проксирование лимитов ChatGPT (`primary_window` / `secondary_window`) для VS Code-индикатора. |

---

## Трансляция протоколов

### Запрос (`translate_request.py`)
- `system` → первый элемент `input` с `role: "developer"`; неподдерживаемые Anthropic-поля (`temperature`, `top_p`, `top_k`, `stop_sequences`, `metadata`, `cache_control`) отбрасываются.
- Все запросы к upstream всегда отправляются со `stream: true`, `store: false`, `include: ["reasoning.encrypted_content"]`.
- Контент:
  - `image` (base64 или HTTP(S)-URL) → `input_image`.
  - `document` (`source.type=text`) → буквальный `input_text`; PDF/файлы по base64 или URL → `input_file`.
  - `tool_use` / `tool_result` → `function_call` / `function_call_output` (включая изображения и документы внутри `tool_result`).
  - `thinking.signature` (кроме внутреннего маркера `cpa:commentary:v1`) → элемент `reasoning` с `encrypted_content` для сохранения цепочки рассуждений между шагами.
- Имена инструментов и `call_id` укорачиваются до лимита OpenAI в `64` символа с обратимой картой и дедупликацией; из JSON Schema инструментов удаляются `$schema`, `$id` и несовместимые Unicode property escapes (`\p{...}`).
- `output_config.format.type == "json_schema"` переводится в строгий `text.format`.

### Ответ (`translate_response.py`)
- Реализован конечный автомат `StreamTranslator`, обеспечивающий строгую последовательность Anthropic SSE (`message_start` → `content_block_start` / `content_block_delta` / `content_block_stop` → `message_delta` → `message_stop`).
- Одновременно открыт только один блок (`thinking` XOR `text` XOR `tool_use`).
- Параллельные `function_call` от upstream буферизуются и отдаются клиенту строго по очереди (FIFO), с валидацией JSON-аргументов.
- Сообщения с `phase == "commentary"` транслируются в `thinking`-блоки без дублирования в основной текст.
- Обрыв потока без финального `response.completed` / `response.incomplete` или невалидные аргументы инструмента возвращают ошибку (HTTP `502` / SSE `event: error`), а не ложный успех.

---

## Модель безопасности

- **Только loopback по умолчанию**: без непустого `api_keys` шлюз отказывается стартовать на не-loopback адресах (`0.0.0.0`, `::`, внешних IP).
- **Сравнение ключей и OAuth-параметров**: локальные `api_keys`, OAuth `state` и SIWC `nonce` проверяются через `hmac.compare_digest`.
- **Права файлов с секретами**: каталог `auth/` имеет права `0700`; файлы `config.json`, `auth/*.json` и `siwc-client.json` создаются атомарно через `mkstemp` с правами `0600` до записи секретов.
- **Межпроцессная блокировка refresh**: транзакции обновления токенов (`get_valid_access_token`) защищены POSIX `fcntl.flock` с перепроверкой актуального credential после захвата блокировки, что безопасно при ротации `refresh_token` в SIWC между параллельными процессами (сервером и CLI).
- **Защита от утечки токенов через редиректы**: все исходящие HTTP-клиенты (`auth.py`, `upstream.py`, `model_picker.py`) используют системно отключённые редиректы (`HTTPRedirectHandler` → `None`) и обходят системный прокси (`ProxyHandler({})`).
- **Конфиденциальность логов**: тексты сообщений и OAuth-токены не записываются в лог шлюза.

---

## Известные ограничения

- `/v1/messages/count_tokens` работает как локальная эвристика без обращения к upstream.
- Поддерживается один активный аккаунт за раз (выбирается самый свежий credential в `auth/`).
- Server-side инструменты Anthropic в ответах OpenAI (например, `server_tool_use`) не транслируются.
- Назначение `config.json` без hot-reload: для применения изменений требуется перезапуск процесса шлюза.
