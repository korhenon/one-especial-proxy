#!/usr/bin/env bash
# Останавливает процесс claude-gpt-gateway, относящийся к этой директории.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="${SCRIPT_DIR}/logs/gateway.pid"
stopped=0

stop_pid() {
  local pid="$1"
  [[ -n "$pid" ]] || return 0
  if kill -0 "$pid" 2>/dev/null; then
    echo "Останавливаю шлюз pid=${pid}"
    if kill "$pid" 2>/dev/null; then
      stopped=1
    fi
  fi
}

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  stop_pid "$PID"
  rm -f "$PID_FILE"
fi

for pid in $(pgrep -f "${SCRIPT_DIR}/gateway.py" 2>/dev/null || true); do
  stop_pid "$pid"
done

if [[ $stopped -eq 0 ]]; then
  echo "Процесс шлюза не найден."
fi
exit 0
