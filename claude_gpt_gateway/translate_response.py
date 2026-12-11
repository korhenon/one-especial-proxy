"""Перевод OpenAI Responses SSE -> Anthropic Messages SSE (и non-stream).

Основные правила трансляции:
  * message_start только после response.created
  * одновременно открыт ровно один блок (thinking XOR text XOR tool_use)
  * lazy-открытие блоков по первому дельта-событию
  * reasoning.encrypted_content -> signature_delta (round-trip в следующий запрос)
  * commentary (phase=commentary) -> thinking-блок с маркером cpa:commentary:v1,
    без дублирования в текст
  * function_call -> tool_use: id=call_id, arguments строковыми фрагментами
    через input_json_delta; вызовы строго последовательны (FIFO-очередь)
  * отказ/лимит имеют приоритет над tool_use; usage только в message_delta
  * успех только после response.completed/response.incomplete; невалидные tool inputs — ошибка
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid

from .upstream import UpstreamError

COMMENTARY_SIGNATURE = "cpa:commentary:v1"
_INVALID_ID_RE = re.compile(r"[^a-zA-Z0-9_-]")


def sanitize_tool_id(call_id: str, counter: int = 0) -> str:
    if not call_id:
        return f"toolu_gateway_{counter}"
    cleaned = _INVALID_ID_RE.sub("_", call_id)
    if len(cleaned) <= 64:
        return cleaned
    digest = hashlib.sha256(call_id.encode()).hexdigest()[:8]
    return cleaned[: 64 - len(digest) - 1] + "_" + digest


def map_stop_reason(reason: str, has_tool_call: bool) -> str:
    reason = (reason or "").strip()
    if reason in ("refusal", "content_filter"):
        return "refusal"
    if reason in ("max_tokens", "max_output_tokens"):
        return "max_tokens"
    if reason == "model_context_window_exceeded":
        return reason
    if has_tool_call:
        return "tool_use"
    if reason in ("", "stop", "completed"):
        return "end_turn"
    if reason in ("tool_use", "tool_calls", "function_call"):
        return "end_turn"
    if reason in ("end_turn", "stop_sequence", "pause_turn"):
        return reason
    return "end_turn"


def _invalid_response(message: str) -> UpstreamError:
    return UpstreamError(502, f"Некорректный ответ upstream: {message}")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Недопустимая JSON-константа: {value}")


def _parse_tool_arguments(arguments: object) -> dict:
    if not isinstance(arguments, str):
        raise _invalid_response("function_call.arguments должен быть строкой JSON-объекта.")
    try:
        parsed = json.loads(arguments, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as exc:
        raise _invalid_response("function_call.arguments содержит невалидный или оборванный JSON.") from exc
    if not isinstance(parsed, dict):
        raise _invalid_response("function_call.arguments должен содержать JSON-объект.")
    return parsed


def _validate_function_call(item: dict) -> None:
    if item.get("status") not in (None, "completed"):
        raise _invalid_response("Незавершённый function_call нельзя исполнять.")
    if not isinstance(item.get("name"), str) or not item["name"].strip():
        raise _invalid_response("function_call не содержит имени инструмента.")


def _validate_response(response: dict) -> None:
    if not isinstance(response, dict):
        raise _invalid_response("Финальное событие не содержит response.")
    status = response.get("status")
    if status not in (None, "completed", "incomplete") or response.get("error"):
        error = response.get("error") or {}
        message = error.get("message") if isinstance(error, dict) else str(error)
        raise _invalid_response(message or f"Ответ не завершён успешно (status={status}).")
    if status == "incomplete":
        reason = StreamTranslator._resolve_stop_reason(response)
        if not reason or map_stop_reason(reason, False) == "end_turn":
            raise _invalid_response("response.incomplete не содержит распознанной причины остановки.")


def _has_refusal(response: dict) -> bool:
    return any(
        isinstance(item, dict) and item.get("type") == "message"
        and any(isinstance(part, dict) and part.get("type") == "refusal"
                for part in item.get("content") or [])
        for item in response.get("output") or []
    )


def _reasoning_text(item: dict) -> str:
    return "".join(
        part.get("text", "") for part in item.get("summary") or [] if isinstance(part, dict)
    ) or "".join(
        part.get("text", "") for part in item.get("content") or []
        if isinstance(part, dict) and part.get("type") in ("summary_text", "output_text", "text")
    )


def map_usage(usage: dict | None) -> dict:
    usage = usage or {}
    details = usage.get("input_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    cache_write = int(details.get("cache_write_tokens") or details.get("cache_creation_tokens") or 0)
    input_tokens = max(int(usage.get("input_tokens") or 0) - cached - cache_write, 0)
    out = {
        "input_tokens": input_tokens,
        "output_tokens": int(usage.get("output_tokens") or 0),
    }
    if cached > 0:
        out["cache_read_input_tokens"] = cached
    if cache_write > 0:
        out["cache_creation_input_tokens"] = cache_write
    out_details = usage.get("output_tokens_details") or {}
    thinking_tokens = out_details.get("reasoning_tokens")
    if isinstance(thinking_tokens, (int, float)) and not isinstance(thinking_tokens, bool) and thinking_tokens >= 0:
        out["output_tokens_details"] = {
            "thinking_tokens": min(int(thinking_tokens), out["output_tokens"])
        }
    return out


def _sse(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class _FunctionCall:
    __slots__ = ("name", "call_id", "arguments", "sent", "done", "block_index", "started", "closed")

    def __init__(self) -> None:
        self.name = ""
        self.call_id = ""
        self.arguments = ""
        self.sent = 0          # сколько символов arguments уже отправлено
        self.done = False
        self.block_index = -1
        self.started = False
        self.closed = False


class _MessageContent:
    def __init__(self) -> None:
        self.phase = ""
        self.parts: dict[tuple[int, str], str] = {}


class StreamTranslator:
    """Конечный автомат: события Responses SSE -> события Anthropic SSE.

    Использование:
        tr = StreamTranslator(reverse_name_map)
        for responses_event in sse_events:      # dict {"event":..., "data":...}
            for chunk in tr.feed(responses_event):
                yield chunk                      # готовые SSE-строки Anthropic
        for chunk in tr.finish(): yield chunk    # error, если upstream оборвался
    """

    def __init__(self, reverse_name_map: dict[str, str] | None = None):
        self.reverse_name_map = reverse_name_map or {}
        self.block_index = 0
        self.text_open = False
        self.thinking_open = False
        self.has_tool_use = False
        self.has_refusal = False
        self.messages: dict[str, _MessageContent] = {}
        self.current_message: _MessageContent | None = None
        self.commentary_open = False
        self.thinking_signature = ""
        self.thinking_summary_seen = False
        self.completed_reasoning: set[str] = set()
        self.message_started = False
        self.finished = False
        self.response_id = ""
        self.response_model = ""
        self.calls: dict[str, _FunctionCall] = {}
        self.call_queue: list[_FunctionCall] = []
        self.active_call: _FunctionCall | None = None
        self.deferred: list[dict] = []
        self._id_counter = 0

    # --- эмиссия примитивов ---

    def _start_block(self, block: dict) -> str:
        out = _sse("content_block_start", {
            "type": "content_block_start",
            "index": self.block_index,
            "content_block": block,
        })
        return out

    def _delta(self, delta: dict, index: int | None = None) -> str:
        return _sse("content_block_delta", {
            "type": "content_block_delta",
            "index": self.block_index if index is None else index,
            "delta": delta,
        })

    def _stop_block(self, index: int | None = None) -> str:
        return _sse("content_block_stop", {
            "type": "content_block_stop",
            "index": self.block_index if index is None else index,
        })

    def _stop_text(self) -> list[str]:
        out = []
        if self.text_open:
            out.append(self._stop_block())
            self.block_index += 1
            self.text_open = False
        return out

    def _finalize_thinking(self) -> list[str]:
        out = []
        if self.thinking_open:
            if self.thinking_signature:
                out.append(self._delta({"type": "signature_delta", "signature": self.thinking_signature}))
            out.append(self._stop_block())
            self.block_index += 1
            self.thinking_open = False
            self.commentary_open = False
        self.thinking_signature = ""
        self.thinking_summary_seen = False
        return out

    def _open_thinking(self) -> list[str]:
        out = []
        if not self.thinking_open:
            out += self._stop_text()
            out.append(self._start_block({"type": "thinking", "thinking": ""}))
            self.thinking_open = True
        return out

    def _open_text(self) -> list[str]:
        out = []
        if not self.text_open:
            out += self._finalize_thinking()
            out.append(self._start_block({"type": "text", "text": ""}))
            self.text_open = True
        return out

    # --- function calls ---

    def _find_call(self, event: dict, item: dict | None = None) -> _FunctionCall:
        keys = []
        src = item or {}
        if src.get("call_id"):
            keys.append(f"call:{src['call_id']}")
        if event.get("call_id"):
            keys.append(f"call:{event['call_id']}")
        if src.get("id"):
            keys.append(f"item:{src['id']}")
        if event.get("item_id"):
            keys.append(f"item:{event['item_id']}")
        if event.get("output_index") is not None:
            keys.append(f"output:{event['output_index']}")
        matches = {self.calls[key] for key in keys if key in self.calls}
        if len(matches) > 1:
            raise _invalid_response("Противоречивые идентификаторы function_call.")
        if matches:
            call = matches.pop()
        else:
            call = _FunctionCall()
            self.call_queue.append(call)
        name = src.get("name")
        call_id = src.get("call_id") or event.get("call_id")
        if name:
            if call.started and name != call.name:
                raise _invalid_response("Имя function_call изменилось после начала вызова.")
            call.name = name
        if call_id:
            if call.started and call_id != call.call_id:
                raise _invalid_response("call_id изменился после начала вызова.")
            call.call_id = call_id
        for key in keys:
            self.calls[key] = call
        return call

    @staticmethod
    def _set_call_arguments(call: _FunctionCall, arguments: object) -> None:
        if not isinstance(arguments, str):
            raise _invalid_response("function_call.arguments должен быть строкой.")
        if not arguments.startswith(call.arguments):
            raise _invalid_response("Финальные аргументы function_call противоречат дельтам.")
        if call.closed and arguments != call.arguments:
            raise _invalid_response("Аргументы function_call изменились после завершения вызова.")
        call.arguments = arguments

    def _drain_queue(self) -> list[str]:
        """Запускает/продолжает вызовы строго по одному."""
        out: list[str] = []
        while True:
            if self.active_call is None or self.active_call.closed:
                # следующий именованный вызов из очереди
                nxt = None
                for call in self.call_queue:
                    if not call.closed:
                        if not call.started and call.name:
                            nxt = call
                        break
                if nxt is None:
                    self.active_call = None
                    break
                self.active_call = nxt
                out += self._finalize_thinking()
                out += self._stop_text()
                nxt.block_index = self.block_index
                self.block_index += 1
                tool_id = sanitize_tool_id(nxt.call_id, self._id_counter)
                self._id_counter += 1
                name = self.reverse_name_map.get(nxt.name, nxt.name)
                out.append(self._start_block_at(nxt.block_index, {
                    "type": "tool_use", "id": tool_id, "name": name, "input": {},
                }))
                out.append(self._delta_at(nxt.block_index, {
                    "type": "input_json_delta", "partial_json": "",
                }))
                nxt.started = True
                self.has_tool_use = True
            call = self.active_call
            if call.arguments and call.sent < len(call.arguments):
                fragment = call.arguments[call.sent:]
                out.append(self._delta_at(call.block_index, {
                    "type": "input_json_delta", "partial_json": fragment,
                }))
                call.sent = len(call.arguments)
            if call.done:
                _parse_tool_arguments(call.arguments)
                out.append(self._stop_block_at(call.block_index))
                call.closed = True
                self.active_call = None
                continue
            break
        return out

    def _start_block_at(self, index: int, block: dict) -> str:
        return _sse("content_block_start", {
            "type": "content_block_start", "index": index, "content_block": block,
        })

    def _delta_at(self, index: int, delta: dict) -> str:
        return _sse("content_block_delta", {
            "type": "content_block_delta", "index": index, "delta": delta,
        })

    def _stop_block_at(self, index: int) -> str:
        return _sse("content_block_stop", {"type": "content_block_stop", "index": index})

    # --- основная обработка ---

    def feed(self, event: dict) -> list[str]:
        """event: {"event": <str>, "data": <dict>}. Возвращает список SSE-строк Anthropic."""
        if self.finished:
            return []
        etype = event.get("event") or ""
        data = event.get("data")
        if not isinstance(data, dict):
            return []

        # Пока активен tool-блок, посторонние события буферизуются.
        buffering_active = self.active_call is not None and not self.active_call.closed
        passthrough = etype in (
            "error", "response.completed", "response.incomplete", "response.failed",
            "response.function_call_arguments.delta", "response.function_call_arguments.done",
        ) or (
            etype in ("response.output_item.added", "response.output_item.done")
            and isinstance(data.get("item"), dict)
            and data["item"].get("type") == "function_call"
        )
        if buffering_active and not passthrough:
            self.deferred.append(event)
            return []

        handler = getattr(self, "_on_" + etype.replace(".", "_"), None)
        if handler is None:
            return []
        try:
            out = handler(data)
            if self.active_call is None and not self.finished:
                deferred, self.deferred = self.deferred, []
                for pending in deferred:
                    out += self.feed(pending)
            return out
        except UpstreamError as exc:
            return self._on_error({"message": exc.message})

    def _ensure_message_started(self) -> list[str]:
        if self.message_started:
            return []
        self.message_started = True
        return [_sse("message_start", {"type": "message_start", "message": {
            "id": self.response_id or f"msg_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "role": "assistant",
            "model": self.response_model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }})]

    # --- содержимое сообщений (дедупликация delta/done/финального output) ---

    def _find_message(self, data: dict, item: dict | None = None, *, new: bool = False) -> _MessageContent:
        item = item or {}
        keys = []
        if item.get("id") or data.get("item_id"):
            keys.append(f"item:{item.get('id') or data['item_id']}")
        if data.get("output_index") is not None:
            keys.append(f"output:{data['output_index']}")
        message = next((self.messages[key] for key in keys if key in self.messages), None)
        if message is None:
            message = self.current_message if not keys and not new else None
        if message is None:
            message = _MessageContent()
        if item.get("phase"):
            message.phase = item["phase"]
        for key in keys:
            self.messages[key] = message
        self.current_message = message
        return message

    def _emit_message_text(self, message: _MessageContent, kind: str, text: str) -> list[str]:
        if kind == "refusal":
            self.has_refusal = True
        if not text:
            return []
        if kind != "refusal" and message.phase == "commentary":
            self.commentary_open = True
            out = self._open_thinking()
            self.thinking_signature = COMMENTARY_SIGNATURE
            out.append(self._delta({"type": "thinking_delta", "thinking": text}))
            return out
        out = self._open_text()
        out.append(self._delta({"type": "text_delta", "text": text}))
        return out

    def _message_delta(self, data: dict, kind: str) -> list[str]:
        message = self._find_message(data)
        text = data.get("delta") or ""
        key = (data.get("content_index", 0), kind)
        message.parts[key] = message.parts.get(key, "") + text
        return self._emit_message_text(message, kind, text)

    def _complete_message_part(self, message: _MessageContent, index: int, part: dict) -> list[str]:
        kind = part.get("type")
        if kind not in ("output_text", "refusal"):
            return []
        text = part.get("refusal" if kind == "refusal" else "text")
        if text is None:
            return self._emit_message_text(message, kind, "")
        if not isinstance(text, str):
            raise _invalid_response("Содержимое message должно быть строкой.")
        key = (index, kind)
        previous = message.parts.get(key, "")
        if not text.startswith(previous):
            raise _invalid_response("Финальное содержимое message противоречит дельтам.")
        message.parts[key] = text
        return self._emit_message_text(message, kind, text[len(previous):])

    # --- обработчики событий ---

    def _on_response_created(self, data: dict) -> list[str]:
        response = data.get("response") or {}
        self.response_id = response.get("id") or ""
        self.response_model = response.get("model") or ""
        return self._ensure_message_started()

    def _on_error(self, data: dict) -> list[str]:
        err = data.get("error") or data
        if not isinstance(err, dict):
            err = {"message": str(err)}
        etype = err.get("type") or err.get("error_type") or "api_error"
        message = err.get("message") or data.get("message") or err.get("code") or etype
        code = err.get("code") or ""
        if code == "cyber_policy" or etype == "invalid_request":
            etype = "invalid_request_error"
        self.finished = True
        out = self._ensure_message_started()
        out.append(_sse("error", {"type": "error", "error": {"type": etype, "message": str(message)}}))
        return out

    def _on_response_failed(self, data: dict) -> list[str]:
        response = data.get("response") or {}
        err = response.get("error") or {}
        return self._on_error({"error": err or {"message": "Upstream вернул response.failed"}})

    def _on_response_output_item_added(self, data: dict) -> list[str]:
        item = data.get("item") or {}
        itype = item.get("type")
        if itype == "message":
            out = self._finalize_thinking()
            out += self._stop_text()
            message = self._find_message(data, item, new=True)
            self.commentary_open = message.phase == "commentary"
            return out
        if itype == "function_call":
            out = self._finalize_thinking()
            out += self._stop_text()
            self.commentary_open = False
            call = self._find_call(data, item)
            if item.get("arguments"):
                self._set_call_arguments(call, item["arguments"])
            out += self._drain_queue()
            return out
        if itype == "reasoning":
            out = self._stop_text()
            out += self._finalize_thinking()
            if item.get("encrypted_content"):
                self.thinking_signature = item["encrypted_content"]
            return out
        return []

    def _on_response_reasoning_summary_part_added(self, data: dict) -> list[str]:
        out = self._stop_text()
        if self.thinking_open:
            out.append(self._delta({"type": "thinking_delta", "thinking": "\n\n"}))
        else:
            out += self._open_thinking()
        self.thinking_summary_seen = True
        return out

    def _on_response_reasoning_summary_text_delta(self, data: dict) -> list[str]:
        return self._thinking_delta(data.get("delta") or "")

    def _on_response_reasoning_text_delta(self, data: dict) -> list[str]:
        return self._thinking_delta(data.get("delta") or "")

    def _thinking_delta(self, text: str) -> list[str]:
        if not text:
            return []
        out = self._stop_text()
        out += self._open_thinking()
        out.append(self._delta({"type": "thinking_delta", "thinking": text}))
        self.thinking_summary_seen = True
        return out

    def _on_response_reasoning_summary_part_done(self, data: dict) -> list[str]:
        return []  # намеренно no-op: блок закроется на output_item.done

    def _on_response_content_part_added(self, data: dict) -> list[str]:
        part = data.get("part") or {}
        kind = part.get("type")
        if kind in ("output_text", "refusal"):
            message = self._find_message(data)
            if kind == "refusal":
                self.has_refusal = True
            if kind == "output_text" and message.phase == "commentary":
                self.commentary_open = True
                out = self._open_thinking()
                self.thinking_signature = COMMENTARY_SIGNATURE
                return out
            return self._open_text()
        return self._finalize_thinking()

    def _on_response_output_text_delta(self, data: dict) -> list[str]:
        return self._message_delta(data, "output_text")

    def _on_response_refusal_delta(self, data: dict) -> list[str]:
        return self._message_delta(data, "refusal")

    def _on_response_output_text_done(self, data: dict) -> list[str]:
        return self._complete_message_part(
            self._find_message(data), data.get("content_index", 0),
            {"type": "output_text", "text": data.get("text")},
        )

    def _on_response_refusal_done(self, data: dict) -> list[str]:
        return self._complete_message_part(
            self._find_message(data), data.get("content_index", 0),
            {"type": "refusal", "refusal": data.get("refusal")},
        )

    def _on_response_content_part_done(self, data: dict) -> list[str]:
        part = data.get("part") or {}
        if part.get("type") not in ("output_text", "refusal"):
            return []
        message = self._find_message(data)
        out = self._complete_message_part(message, data.get("content_index", 0), part)
        out += self._finalize_thinking()
        out += self._stop_text()
        return out

    def _on_response_output_item_done(self, data: dict) -> list[str]:
        item = data.get("item") or {}
        itype = item.get("type")
        if itype == "message":
            message = self._find_message(data, item)
            out = []
            for index, part in enumerate(item.get("content") or []):
                if isinstance(part, dict):
                    out += self._complete_message_part(message, index, part)
            out += self._finalize_thinking()
            out += self._stop_text()
            self.commentary_open = False
            return out
        if itype == "function_call":
            _validate_function_call(item)
            out = self._finalize_thinking()
            out += self._stop_text()
            call = self._find_call(data, item)
            if "arguments" in item:
                self._set_call_arguments(call, item["arguments"])
            _parse_tool_arguments(call.arguments)
            call.done = True
            out += self._drain_queue()
            return out
        if itype == "reasoning":
            keys = set()
            if item.get("id") or data.get("item_id"):
                keys.add(f"item:{item.get('id') or data['item_id']}")
            if data.get("output_index") is not None:
                keys.add(f"output:{data['output_index']}")
            already_done = bool(keys & self.completed_reasoning)
            self.completed_reasoning.update(keys)
            if already_done:
                return []
            out = self._stop_text()
            if item.get("encrypted_content"):
                self.thinking_signature = item["encrypted_content"]
            if not self.thinking_summary_seen:
                text = _reasoning_text(item)
                if text.strip():
                    out += self._open_thinking()
                    out.append(self._delta({"type": "thinking_delta", "thinking": text}))
                    self.thinking_summary_seen = True
            if self.thinking_open:
                out += self._finalize_thinking()
            elif self.thinking_signature:
                # signature-only блок
                out.append(self._start_block({"type": "thinking", "thinking": ""}))
                out.append(self._delta({"type": "signature_delta", "signature": self.thinking_signature}))
                out.append(self._stop_block())
                self.block_index += 1
            self.thinking_signature = ""
            self.thinking_summary_seen = False
            return out
        return []

    def _on_response_function_call_arguments_delta(self, data: dict) -> list[str]:
        delta = data.get("delta") or ""
        call = self._find_call(data)
        if call.done or call.closed:
            raise _invalid_response("Аргументы function_call получены после завершения вызова.")
        if not isinstance(delta, str):
            raise _invalid_response("Дельта аргументов function_call должна быть строкой.")
        if delta:
            call.arguments += delta
        return self._drain_queue()

    def _on_response_function_call_arguments_done(self, data: dict) -> list[str]:
        call = self._find_call(data)
        if "arguments" in data:
            self._set_call_arguments(call, data["arguments"])
        _parse_tool_arguments(call.arguments)
        return self._drain_queue()

    def _terminal(self, data: dict) -> list[str]:
        response = data.get("response")
        _validate_response(response)
        self.response_id = response.get("id") or self.response_id
        self.response_model = response.get("model") or self.response_model
        out = self._ensure_message_started()

        # Финальный снимок может содержать недоставленный хвост arguments.
        # Ничего не закрываем до проверки всех вызовов: обрыв — не tool_use.
        for index, item in enumerate(response.get("output") or []):
            if isinstance(item, dict) and item.get("type") == "function_call":
                _validate_function_call(item)
                call = self._find_call({"output_index": index}, item)
                if "arguments" in item:
                    self._set_call_arguments(call, item["arguments"])
                _parse_tool_arguments(call.arguments)
                call.done = True
        if any(not call.done or not call.name for call in self.call_queue):
            raise _invalid_response("Финальный ответ содержит незавершённый function_call.")
        out += self._drain_queue()
        if any(not call.closed for call in self.call_queue):
            raise _invalid_response("Не удалось завершить очередь function_call.")

        # Отложенные message/reasoning-события не должны перекрывать tool-блок.
        deferred, self.deferred = self.deferred, []
        for event in deferred:
            etype = event.get("event") or ""
            handler = getattr(self, "_on_" + etype.replace(".", "_"), None)
            if handler is not None:
                out += handler(event.get("data") or {})
        # Fallback, если message/reasoning пришли только в финальном response.output.
        for index, item in enumerate(response.get("output") or []):
            if isinstance(item, dict) and item.get("type") in ("message", "reasoning"):
                out += self._on_response_output_item_done({"output_index": index, "item": item})
        out += self._finalize_thinking()
        out += self._stop_text()

        stop_raw = "refusal" if self.has_refusal or _has_refusal(response) else self._resolve_stop_reason(response)
        stop_sequence = response.get("stop_sequence") or None
        usage = map_usage(response.get("usage"))
        out.append(_sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": map_stop_reason(stop_raw, self.has_tool_use), "stop_sequence": stop_sequence},
            "usage": usage,
        }))
        out.append(_sse("message_stop", {"type": "message_stop"}))
        self.finished = True
        return out

    @staticmethod
    def _resolve_stop_reason(response: dict) -> str:
        reason = response.get("stop_reason") or ""
        stop_sequence = response.get("stop_sequence") or ""
        incomplete = response.get("incomplete_details") or {}
        if reason in ("", "stop", "completed") and isinstance(incomplete, dict) and incomplete.get("reason"):
            return incomplete["reason"]
        if reason == "stop" and stop_sequence:
            return "stop_sequence"
        if reason:
            return reason
        if stop_sequence:
            return "stop_sequence"
        return ""

    def _on_response_completed(self, data: dict) -> list[str]:
        response = data.get("response")
        if isinstance(response, dict) and response.get("status") not in (None, "completed"):
            raise _invalid_response("response.completed содержит противоречивый status.")
        return self._terminal(data)

    def _on_response_incomplete(self, data: dict) -> list[str]:
        response = data.get("response")
        if isinstance(response, dict):
            if response.get("status") not in (None, "incomplete"):
                raise _invalid_response("response.incomplete содержит противоречивый status.")
            response = dict(response, status="incomplete")
        return self._terminal({"response": response})

    def finish(self) -> list[str]:
        """EOF без completed/incomplete — ошибка, а не успешный end_turn/tool_use."""
        if self.finished:
            return []
        return self._on_error({"message": "Upstream оборвался без response.completed/response.incomplete."})


# ---------------------------------------------------------------------------
# Non-streaming: полный Responses JSON -> Anthropic message JSON
# ---------------------------------------------------------------------------

def convert_non_stream(response: dict, reverse_name_map: dict[str, str] | None = None) -> dict:
    """Raises UpstreamError(502) rather than returning an executable malformed tool."""
    _validate_response(response)
    reverse_name_map = reverse_name_map or {}
    content: list[dict] = []
    has_tool_call = False
    has_refusal = False
    for item in response.get("output") or []:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "reasoning":
            text = _reasoning_text(item)
            signature = item.get("encrypted_content") or ""
            if text.strip() or signature:
                block = {"type": "thinking", "thinking": text}
                if signature:
                    block["signature"] = signature
                content.append(block)
        elif itype == "message":
            for part in item.get("content") or []:
                if not isinstance(part, dict) or part.get("type") not in ("output_text", "refusal"):
                    continue
                refusal = part["type"] == "refusal"
                has_refusal = has_refusal or refusal
                text = part.get("refusal" if refusal else "text", "")
                if not isinstance(text, str):
                    raise _invalid_response("Содержимое message должно быть строкой.")
                if not text:
                    continue
                if item.get("phase") == "commentary" and not refusal:
                    content.append({"type": "thinking", "thinking": text, "signature": COMMENTARY_SIGNATURE})
                else:
                    content.append({"type": "text", "text": text})
        elif itype == "function_call":
            _validate_function_call(item)
            arguments = _parse_tool_arguments(item.get("arguments"))
            name = item["name"]
            content.append({
                "type": "tool_use",
                "id": sanitize_tool_id(item.get("call_id") or "", len(content)),
                "name": reverse_name_map.get(name, name),
                "input": arguments,
            })
            has_tool_call = True
    stop_raw = "refusal" if has_refusal else StreamTranslator._resolve_stop_reason(response)
    return {
        "id": response.get("id") or "",
        "type": "message",
        "role": "assistant",
        "model": response.get("model") or "",
        "content": content,
        "stop_reason": map_stop_reason(stop_raw, has_tool_call),
        "stop_sequence": response.get("stop_sequence") or None,
        "usage": map_usage(response.get("usage")),
    }
