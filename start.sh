#!/usr/bin/env bash
# Запуск claude-gpt-gateway (порт из config.json, по умолчанию 8317).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_PATH="${GATEWAY_CONFIG:-${SCRIPT_DIR}/config.json}"
LOG_DIR="${SCRIPT_DIR}/logs"
PID_FILE="${LOG_DIR}/gateway.pid"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Файл конфигурации не найден: $CONFIG_PATH" >&2
  echo "Создай его командой: python3 \"${SCRIPT_DIR}/init_config.py\"" >&2
  exit 1
fi

find_python() {
  local candidate
  for candidate in \
    "${PYTHON:-}" \
    "$(command -v python3 2>/dev/null || true)" \
    "/opt/homebrew/bin/python3" \
    "/usr/local/bin/python3" \
    /Library/Frameworks/Python.framework/Versions/3.*/bin/python3; do
    [[ -n "$candidate" && -x "$candidate" ]] || continue
    if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

PYTHON="$(find_python)" || {
  echo "Требуется Python 3.10 или новее." >&2
  exit 1
}

mkdir -p "$LOG_DIR"

# -I disables user site-packages, so resolve certifi's bundle before starting.
if CERT_BUNDLE="$("$PYTHON" -m certifi 2>/dev/null)" && [[ -s "$CERT_BUNDLE" ]]; then
  export SSL_CERT_FILE="$CERT_BUNDLE"
fi

read -r LISTEN_HOST LISTEN_PORT < <(
  "$PYTHON" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    cfg = json.load(fh)
host = cfg.get("host") or "127.0.0.1"
port = int(cfg.get("port") or 8317)
if host in ("0.0.0.0", "localhost"):
    host = "127.0.0.1"
elif host == "::":
    host = "::1"
print(host, port)
' "$CONFIG_PATH"
)

HEALTH_HOST="$LISTEN_HOST"
if [[ "$HEALTH_HOST" == *:* ]]; then
  HEALTH_URL="http://[${HEALTH_HOST}]:${LISTEN_PORT}/healthz"
else
  HEALTH_URL="http://${HEALTH_HOST}:${LISTEN_PORT}/healthz"
fi

# launchd supervises the gateway process directly in --foreground mode.
if [[ "${1:-}" == "--foreground" ]]; then
  cd "$SCRIPT_DIR"
  exec "$PYTHON" -I "${SCRIPT_DIR}/gateway.py" serve --config "$CONFIG_PATH"
fi

if curl -fsS --noproxy '*' --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
  echo "Шлюз уже отвечает на ${HEALTH_URL} — пропускаю."
  exit 0
fi

if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:"$LISTEN_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Порт ${LISTEN_PORT} уже занят другим процессом." >&2
  exit 1
fi

cd "$SCRIPT_DIR"
nohup "$PYTHON" -I "${SCRIPT_DIR}/gateway.py" serve --config "$CONFIG_PATH" \
  >> "${LOG_DIR}/gateway.log" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Шлюз запускается (pid ${PID}), лог: ${LOG_DIR}/gateway.log"

for _ in $(seq 1 25); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "Шлюз завершился при старте. Последние строки лога:" >&2
    tail -n 20 "${LOG_DIR}/gateway.log" >&2 || true
    rm -f "$PID_FILE"
    exit 1
  fi
  if BODY="$(curl -s --noproxy '*' --max-time 2 "$HEALTH_URL" 2>/dev/null)" && [[ -n "$BODY" ]]; then
    echo "$BODY"
    exit 0
  fi
  sleep 0.2
done

echo "Шлюз запущен (pid ${PID}), но /healthz не ответил за 5 с; проверь ${LOG_DIR}/gateway.log" >&2
exit 0
