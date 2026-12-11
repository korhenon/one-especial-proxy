# Конфигурация и настройка

Все параметры задаются в `config.json` в корне репозитория (или в файле, переданном через `--config`). После изменения `config.json` перезапустите шлюз (`./stop.sh && ./start.sh`).

---

## Параметры `config.json`

| Ключ | Тип | По умолчанию | Описание |
| --- | --- | --- | --- |
| `host` | `string` | `"127.0.0.1"` | Адрес прослушивания. Для не-loopback (`0.0.0.0`, `::`, LAN IP) обязательно наличие непустого `api_keys`. |
| `port` | `int` | `8317` | Локальный порт HTTP-сервера (`1..65535`). |
| `api_keys` | `string[]` | `[]` | Разрешённые локальные ключи (`x-api-key` или `Authorization: Bearer`). Пустой список разрешён только на loopback. |
| `auth_dir` | `string` | `"auth"` | Каталог для хранения OAuth-токенов и состояния SIWC. Относительные пути считаются от директории `config.json`. |
| `upstream_base_url` | `string` | `"https://chatgpt.com/backend-api/codex"` | Базовый URL для Codex flow. |
| `siwc_upstream_base_url` | `string` | `""` | Переопределение URL для SIWC-потока (по умолчанию `https://api.openai.com/v1`). |
| `fast_mode` | `bool` | `false` | Добавляет `"service_tier": "priority"` для SIWC-запросов (зависит от аккаунта и модели, может расходовать квоту быстрее). |
| `model_map` | `object` | `{}` | Таблица псевдонимов `имя_от_клиента -> upstream_model`. |
| `extra_allowed_models` | `string[]` | `[]` | Дополнительный whitelist моделей, передаваемых как есть. |
| `claude_fallback_model` | `string` | `""` | Модель, на которую автоматически направляются неизвестные `claude-*` запросы. |
| `strict_models` | `bool` | `true` | Если `true`, отклоняет неразрешённые модели с HTTP `400`. Если `false`, пропускает имя модели как есть. |
| `default_model` | `string` | `""` | Модель по умолчанию, если клиент не передал `model`. |
| `timeout_seconds` | `int` | `600` | Таймаут ожидания чтения тела и ответа upstream (в секундах; для сложных рассуждений рекомендуется `1800`). |
| `reasoning_output_tokens` | `int` | `0` | Минимальный общий `max_output_tokens` для явно запрошенных `high`/`xhigh`/`max` рассуждений (включает и reasoning, и финальный текст). |
| `default_reasoning_effort` | `string` | `""` | Уровень по умолчанию для `adaptive`/`auto` thinking (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`). |
| `model_max_output_tokens` | `int` | `0` | Верхний потолок `max_output_tokens` (если `> 0`, ограничивает бюджет ответа). |
| `models_cache_ttl_seconds` | `int` | `600` | Время жизни кэша живого каталога SIWC (`GET /v1/models`). |
| `claude_code_discovery` | `bool` | `false` | Добавляет прозрачные алиасы `anthropic/<model>` в `/v1/models` (и снимает префикс перед отправкой в OpenAI). |
| `sync_model_picker` | `bool` | `false` | Включает управление GPT-only `modelPicker` через `clientconfig --apply` и `SessionStart` hook (`sync-models`). |
| `client_context_tokens` | `int` | `272000` | Общий `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, записываемый командой `clientconfig` (`100000..10000000`). |
| `log_file` | `string` | `""` | Путь к лог-файлу (например, `"logs/gateway.log"`). Относительные пути считаются от директории `config.json`. |

---

## Два потока OAuth-авторизации

Шлюз автоматически выбирает поток по полю `type` самого свежего файла в `auth/` — переключать конфиг вручную не требуется.

| Характеристика | SIWC (`login --flow siwc`, рекомендуется) | Codex (`login`) |
| --- | --- | --- |
| Механизм | Официальный *Sign in with ChatGPT* с динамической регистрацией `client_id` | Публичный `client_id` Codex CLI |
| Состояние клиента | Сохраняется в `auth/siwc-client.json` (`client_id`, `device_id`) | Не требуется |
| Refresh-токены | Строгая ротация `refresh_token` | Стандартный refresh |
| Inference URL | `https://api.openai.com/v1/responses` | `https://chatgpt.com/backend-api/codex/responses` |
| Живой каталог моделей | Доступен (`models --remote`, `contexts`, авто-whitelist) | Недоступен |
| Индикатор `wham/usage` | Недоступен (`401` на `chatgpt.com/backend-api/wham/usage`) | Доступен |

---

## Управление Reasoning Effort и длинными ответами

1. **Приоритет источника уровня усилий**:
   - Если `thinking.type == "disabled"` → `effort = "none"` (если модель не поддерживает отключение reasoning, шлюз вернёт ошибку `400`).
   - Если передан `output_config.effort` → используется явно выбранный уровень (`low`, `medium`, `high`, `xhigh`, `max`).
   - Если `thinking.type == "enabled"` → `thinking.budget_tokens` приблизительно отображается на пороги `<=0: none`, `<=512: minimal`, `<=1024: low`, `<=8192: medium`, `<=24576: high`, `>24576: xhigh`.
   - Если `thinking.type` равен `adaptive` или `auto` → используется `default_reasoning_effort` (или `xhigh`).
   - Вспомогательные вызовы без явного thinking сохраняют `medium` и не раздуваются `reasoning_output_tokens`.

2. **Ограничение по модели**:
   - Для моделей из живого SIWC-каталога берётся список `supported_reasoning_levels`.
   - Если модель поддерживает только `xhigh` (например, `gpt-5.2`), запрос с `max` автоматически прижимается до ближайшего поддерживаемого уровня (`xhigh`).
   - Для всех уровней кроме `none` запрашивается `reasoning.summary: "auto"`, чтобы клиент видел сводку рассуждений, а `reasoning.encrypted_content` переносится между ходами.

---

## Выбор моделей и окна контекста

### Синхронизация меню моделей (`sync_model_picker`)

При `"sync_model_picker": true` команда `python3 gateway.py clientconfig --apply`:
1. Запрашивает актуальный список моделей у локального шлюза (`GET /v1/models?limit=1000`).
2. Заполняет `modelPicker.options` в `~/.claude/settings.json` реальными GPT-моделями (сохраняя пользовательские кастомные строки, права и плагины).
3. Устанавливает `SessionStart` hook (`gateway.py sync-models --hook`), который тихо обновляет список при старте/возобновлении сессии (и не блокирует старт, если шлюз остановлен).

### Ограничения размера контекста в Claude Code

Встроенный gateway discovery в Claude Code считывает только имена и описания моделей, игнорируя числовые поля `max_input_tokens`. Поэтому для неизвестных GPT ID используется одно глобальное значение `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (`client_context_tokens` в `config.json`).

Посмотреть реальные активные окна доступных моделей можно командой:

```bash
python3 gateway.py contexts
```

Если вы работаете с моделью, у которой активное окно составляет `500000` токенов, обновите `client_context_tokens` в `config.json` и примените изменения:

```bash
python3 gateway.py clientconfig --apply
```

После этого перезагрузите окно VS Code (`Developer: Reload Window`). Не оставляйте `500000`, если переключаетесь на модель с активным окном `272000`.
