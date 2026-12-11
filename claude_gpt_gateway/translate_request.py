"""Перевод Anthropic Messages API -> OpenAI Responses API.

Основные правила трансляции:
  * system -> первый input item {role: developer}; instructions остаётся ""
  * temperature/top_p/top_k/stop_sequences/metadata/cache_control -> выбрасываются
  * stream=true, store=false, include=[reasoning.encrypted_content]
  * thinking.budget_tokens -> reasoning.effort (пороги 512/1024/8192/24576)
  * tool_use -> function_call (arguments строкой), tool_result -> function_call_output
  * thinking.signature -> encrypted_content (replay цепочки рассуждений)
  * имена инструментов укорачиваются до 64 символов, карта сохраняется для обратного перевода
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re

MIN_OUTPUT_TOKENS = 16
NAME_LIMIT = 64
NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_MCP_GATEWAY_RE = re.compile(r"^(?:mcp_)?([a-z][a-z0-9-]*?)-[0-9a-f]{6,}(?:-[0-9a-f]+)*_(.+)$")

EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def _supported_efforts(model: str) -> tuple[str, ...]:
    """Documented subsets; unknown models leave final validation to upstream.

    Anthropic max is not universally an OpenAI effort. In particular, GPT-5.2
    tops out at xhigh, whereas GPT-6.1 Sol also supports max.
    """
    if re.match(r"^gpt-6\.1-sol(?:$|-)", model):
        return ("low", "medium", "high", "xhigh", "max")
    if re.match(r"^gpt-5\.2-pro(?:$|-)", model):
        return ("medium", "high", "xhigh")
    if re.match(r"^gpt-5\.2(?:$|-)", model):
        return ("none", "low", "medium", "high", "xhigh")
    if re.match(r"^gpt-5\.1(?:$|-)", model):
        return ("none", "low", "medium", "high")
    if re.match(r"^gpt-5-pro(?:$|-)", model):
        return ("high",)
    if re.match(r"^gpt-5(?:-mini|-nano)?(?:$|-\d{4}-)", model):
        return ("minimal", "low", "medium", "high")
    if re.match(r"^o[134](?:$|-)", model):
        return ("low", "medium", "high")
    return EFFORTS[:-1]


# Пороги budget_tokens -> уровень reasoning (приближение, не точный бюджет).
def budget_to_effort(budget: int) -> str:
    if budget <= 0:
        return "none"
    if budget <= 512:
        return "minimal"
    if budget <= 1024:
        return "low"
    if budget <= 8192:
        return "medium"
    if budget <= 24576:
        return "high"
    return "xhigh"


# ---------------------------------------------------------------------------
# Имена инструментов
# ---------------------------------------------------------------------------

def shorten_name(name: str) -> str:
    if len(name) <= NAME_LIMIT:
        return name
    if name.startswith("mcp__"):
        rest = name[len("mcp__"):]
        m = _MCP_GATEWAY_RE.match(rest)
        if m:
            candidate = f"mcp__{m.group(1)}_{m.group(2)}"
            if len(candidate) <= NAME_LIMIT:
                return candidate
            return candidate[:NAME_LIMIT]
    return name[:NAME_LIMIT]


def build_name_map(names: list[str]) -> dict[str, str]:
    """original -> short (<=64, уникальные, ^[a-zA-Z0-9_-]{1,64}$)."""
    result: dict[str, str] = {}
    used: set[str] = set()
    for name in names:
        short = re.sub(r"[^a-zA-Z0-9_-]", "_", shorten_name(name))[:NAME_LIMIT]
        if short in used:
            base = short
            i = 1
            while True:
                suffix = f"_{i}"
                candidate = base[: NAME_LIMIT - len(suffix)] + suffix
                if candidate not in used:
                    short = candidate
                    break
                i += 1
        used.add(short)
        result[name] = short
    return result


def shorten_call_id(call_id: str) -> str:
    """call_id <= 64 символов; длинный -> префикс + '_' + sha256[:16]."""
    if len(call_id) <= NAME_LIMIT:
        return call_id
    digest = hashlib.sha256(call_id.encode()).hexdigest()[:16]
    return call_id[: NAME_LIMIT - len(digest) - 1] + "_" + digest


# ---------------------------------------------------------------------------
# Схема инструментов
# ---------------------------------------------------------------------------

_UNICODE_PROP_RE = re.compile(r"\\[pP]\{")


def normalize_schema(schema):
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    def walk(node):
        if isinstance(node, dict):
            node.pop("$schema", None)
            node.pop("$id", None)
            pattern = node.get("pattern")
            if isinstance(pattern, str) and _UNICODE_PROP_RE.search(pattern):
                node.pop("pattern", None)
            pattern_props = node.get("patternProperties")
            if isinstance(pattern_props, dict):
                for prop_key in [k for k in pattern_props if isinstance(k, str) and _UNICODE_PROP_RE.search(k)]:
                    pattern_props.pop(prop_key, None)
                if not pattern_props:
                    node.pop("patternProperties", None)
            for value in list(node.values()):
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    schema = json.loads(json.dumps(schema))
    walk(schema)
    if not schema.get("type"):
        schema["type"] = "object"
    if schema.get("type") == "object" and "properties" not in schema:
        schema["properties"] = {}
    return schema


# ---------------------------------------------------------------------------
# Основной перевод
# ---------------------------------------------------------------------------

def _content_blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    return []


def _image_part(block: dict) -> dict | None:
    source = block.get("source") or {}
    if source.get("type") == "url" and str(source.get("url", "")).startswith(("http://", "https://")):
        return {"type": "input_image", "image_url": source["url"]}
    data = source.get("data") or source.get("base64")
    if data:
        media = source.get("media_type") or source.get("mime_type") or "application/octet-stream"
        return {"type": "input_image", "image_url": f"data:{media};base64,{data}"}
    if source.get("type") == "file" and source.get("file_id"):
        raise ValueError("Anthropic file_id нельзя использовать в GPT; передайте изображение как base64.")
    return None


def _document_part(block: dict) -> dict:
    source = block.get("source") or {}
    if not isinstance(source, dict):
        raise ValueError("Источник document должен быть объектом.")

    media = source.get("media_type") or source.get("mime_type") or "application/octet-stream"
    filename = (
        source.get("filename")
        or block.get("filename")
        or block.get("title")
    )
    if not isinstance(filename, str) or not filename:
        extension = mimetypes.guess_extension(media, strict=False) or ""
        filename = f"document{extension}"

    if source.get("type") == "text":
        data = source.get("data")
        if not isinstance(data, str):
            raise ValueError("source.data текстового document должен быть строкой.")
        return {"type": "input_text", "text": data}

    data = source.get("data") or source.get("base64")
    if data:
        return {
            "type": "input_file",
            "file_data": f"data:{media};base64,{data}",
            "filename": filename,
        }

    url = source.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        return {"type": "input_file", "file_url": url}

    if source.get("type") == "file" and source.get("file_id"):
        raise ValueError("Anthropic file_id нельзя использовать в GPT; передайте файл как base64 или URL.")
    raise ValueError("Для document нужен base64-файл или HTTP(S)-ссылка.")


class RequestTranslator:
    """Переводит один Anthropic-запрос в Responses-тело + хранит карты имён."""

    def __init__(self) -> None:
        self.name_map: dict[str, str] = {}       # original -> short
        self.reverse_name_map: dict[str, str] = {}  # short -> original

    def translate(
        self, payload: dict, upstream_model: str, session_id: str, *,
        siwc: bool = False, fast_mode: bool = False,
        model_info: dict | None = None, default_effort: str = "",
        reasoning_output_tokens: int = 0, max_output_limit: int = 0,
    ) -> dict:
        tool_names = [
            t.get("name") for t in payload.get("tools") or []
            if isinstance(t, dict) and t.get("name")
        ]
        # Имена из истории (tool_use) тоже должны попадать в карту.
        for message in payload.get("messages") or []:
            for block in _content_blocks(message.get("content")):
                if block.get("type") == "tool_use" and block.get("name"):
                    tool_names.append(block["name"])
        self.name_map = build_name_map(sorted(set(tool_names)))
        self.reverse_name_map = {v: k for k, v in self.name_map.items()}

        body: dict = {
            "model": upstream_model,
            "instructions": "",
            "stream": True,
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if siwc and fast_mode:
            body["service_tier"] = "priority"

        max_tokens = payload.get("max_tokens") or payload.get("max_output_tokens")
        if isinstance(max_tokens, (int, float)) and not isinstance(max_tokens, bool) and max_tokens >= 1:
            body["max_output_tokens"] = max(int(max_tokens), MIN_OUTPUT_TOKENS)

        info = model_info or {}
        effort = self._reasoning_effort(
            payload, upstream_model,
            supported_efforts=info.get("supported_reasoning_levels"), default_effort=default_effort,
        )
        thinking = payload.get("thinking") or {}
        explicit_reasoning = thinking.get("type") in ("enabled", "adaptive", "auto") or bool(
            (payload.get("output_config") or {}).get("effort")
        )
        # Opt-in policy: large budgets only for explicitly requested deep
        # reasoning, never for short low-effort classifiers/helper calls.
        if reasoning_output_tokens and explicit_reasoning and effort in ("high", "xhigh", "max"):
            body["max_output_tokens"] = max(body.get("max_output_tokens", 0), reasoning_output_tokens)
        limits = [value for value in (max_output_limit, info.get("max_output_tokens"))
                  if type(value) is int and value > 0]
        if limits and "max_output_tokens" in body:
            body["max_output_tokens"] = min(body["max_output_tokens"], min(limits))
        body["reasoning"] = {"effort": effort}
        if effort != "none" and info.get("supports_reasoning_summary_parameter") is not False:
            # encrypted_content is for replay, not a visible thinking summary.
            body["reasoning"]["summary"] = "auto"
        output_cfg = payload.get("output_config") or {}
        if "format" in output_cfg:
            output_format = output_cfg["format"]
            if not isinstance(output_format, dict) or output_format.get("type") != "json_schema":
                raise ValueError("Поддерживается только output_config.format.type=json_schema.")
            schema = output_format.get("schema")
            if not isinstance(schema, dict):
                raise ValueError("output_config.format.schema должен быть JSON Schema объектом.")
            # Do not weaken/modify the requested schema: unsupported strict
            # schemas must produce an explicit upstream error, never prose.
            body["text"] = {"format": {
                "type": "json_schema", "name": "response", "strict": True,
                "schema": json.loads(json.dumps(schema)),
            }}
        body["tool_choice"] = self._tool_choice(payload)
        body["parallel_tool_calls"] = info.get("supports_parallel_tool_calls") is not False and not bool(
            isinstance(payload.get("tool_choice"), dict)
            and payload["tool_choice"].get("disable_parallel_tool_use")
        )

        tools = self._translate_tools(payload.get("tools"))
        if tools:
            body["tools"] = tools

        body["input"] = self._translate_input(payload)

        if session_id:
            body["prompt_cache_key"] = session_id

        if siwc and not body.get("instructions"):
            # SIWC-путь api.openai.com/v1: пустые instructions не отправляются.
            body.pop("instructions", None)

        return body

    # --- отдельные части ---

    def _reasoning_effort(
        self, payload: dict, model: str = "", *,
        supported_efforts: list[str] | None = None, default_effort: str = "",
    ) -> str:
        thinking = payload.get("thinking") or {}
        output_cfg = payload.get("output_config") or {}
        if not isinstance(thinking, dict) or not isinstance(output_cfg, dict):
            raise ValueError("thinking и output_config должны быть объектами.")
        cfg_effort = str(output_cfg.get("effort") or "").strip().lower()
        if cfg_effort and cfg_effort not in EFFORTS:
            raise ValueError(f"Неизвестный reasoning effort: {cfg_effort}.")
        ttype = thinking.get("type")
        if ttype == "disabled":
            effort = "none"
        elif cfg_effort:
            # The explicit UI effort must not be masked by a legacy token budget.
            effort = cfg_effort
        elif ttype == "enabled":
            budget = thinking.get("budget_tokens")
            effort = (
                budget_to_effort(int(budget))
                if isinstance(budget, (int, float)) and not isinstance(budget, bool)
                else (default_effort or "medium")
            )
        elif ttype in ("adaptive", "auto"):
            effort = default_effort or "xhigh"
        else:
            # Helpers without an explicit reasoning request keep their original
            # medium effort as well as their short output budget.
            effort = "medium"

        # Prefer the live catalog, including max support in newly released
        # models; never map max down just because a model name is unfamiliar.
        live = tuple(value for value in (supported_efforts or []) if value in EFFORTS)
        supported = live or _supported_efforts(model)
        if effort in supported:
            return effort
        if effort == "none":
            raise ValueError(f"Модель {model} не поддерживает отключение reasoning.")
        # Clamp the qualitative budget to the model's documented range.
        # Never send max to a model that only accepts xhigh (or high).
        rank = EFFORTS.index(effort)
        return min(supported, key=lambda value: abs(EFFORTS.index(value) - rank))

    def _tool_choice(self, payload: dict) -> object:
        if not payload.get("tools"):
            return "auto"
        tc = payload.get("tool_choice")
        if not isinstance(tc, dict):
            return "auto"
        ttype = tc.get("type")
        if ttype == "any":
            return "required"
        if ttype == "none":
            return "none"
        if ttype == "tool":
            name = tc.get("name") or ""
            if not name:
                return "auto"
            return {"type": "function", "name": self.name_map.get(name, shorten_name(name))}
        return "auto"

    def _translate_tools(self, tools) -> list[dict]:
        result = []
        for tool in tools or []:
            if not isinstance(tool, dict):
                continue
            name = tool.get("name") or ""
            if tool.get("type", "").startswith("web_search"):
                entry: dict = {"type": "web_search"}
                if isinstance(tool.get("allowed_domains"), list):
                    entry["filters"] = {"allowed_domains": tool["allowed_domains"]}
                result.append(entry)
                continue
            entry = {
                "type": "function",
                "name": self.name_map.get(name, shorten_name(name)),
                "description": tool.get("description", ""),
                "parameters": normalize_schema(tool.get("input_schema")),
                "strict": bool(tool.get("strict", False)),
            }
            result.append(entry)
        return result

    def _translate_input(self, payload: dict) -> list[dict]:
        items: list[dict] = []

        # system -> developer item
        system = payload.get("system")
        system_texts = []
        if isinstance(system, str):
            system_texts.append(system)
        elif isinstance(system, list):
            for block in system:
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                    system_texts.append(block["text"])
        for text in system_texts:
            if text.strip():
                items.append({
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": text}],
                })

        # сообщения
        for message in payload.get("messages") or []:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            blocks = _content_blocks(message.get("content"))
            pending_parts: list[dict] = []
            pending_role = None

            def flush():
                nonlocal pending_parts, pending_role
                if pending_parts:
                    items.append({
                        "type": "message",
                        "role": pending_role,
                        "content": pending_parts,
                    })
                pending_parts = []
                pending_role = None

            for block in blocks:
                btype = block.get("type")
                if btype == "text":
                    part_role = "developer" if role in ("system", "developer") else role
                    if part_role not in ("user", "assistant", "developer"):
                        raise ValueError(f"Неподдерживаемая роль сообщения: {role}.")
                    part_type = "output_text" if part_role == "assistant" else "input_text"
                    if pending_role != part_role:
                        flush()
                        pending_role = part_role
                    pending_parts.append({"type": part_type, "text": block.get("text") or ""})
                elif btype == "image":
                    part_role = "user" if role == "user" else "assistant"
                    if pending_role != part_role:
                        flush()
                        pending_role = part_role
                    part = _image_part(block)
                    if part:
                        pending_parts.append(part)
                elif btype in ("document", "container_upload"):
                    flush()
                    items.append({
                        "type": "message",
                        "role": "user",
                        "content": [_document_part(block)],
                    })
                elif btype == "tool_use":
                    flush()
                    call_id = shorten_call_id(str(block.get("id") or ""))
                    name = block.get("name") or ""
                    items.append({
                        "type": "function_call",
                        "call_id": call_id,
                        "name": self.name_map.get(name, shorten_name(name)),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    })
                elif btype == "tool_result":
                    flush()
                    output = self._tool_result_output(block.get("content"))
                    if block.get("is_error"):
                        marker = "Tool execution failed (is_error=true)."
                        output = marker + "\n" + output if isinstance(output, str) else [
                            {"type": "input_text", "text": marker}, *output,
                        ]
                    items.append({
                        "type": "function_call_output",
                        "call_id": shorten_call_id(str(block.get("tool_use_id") or "")),
                        "output": output,
                    })
                elif btype == "thinking":
                    flush()
                    signature = block.get("signature") or ""
                    if signature and not signature.startswith("cpa:commentary"):
                        items.append({
                            "type": "reasoning",
                            "summary": [],
                            "content": None,
                            "encrypted_content": signature,
                        })
                # redacted_thinking, cache_control и пр. — пропускаем
            flush()

        return items

    @staticmethod
    def _tool_result_output(content) -> object:
        blocks = _content_blocks(content)
        if isinstance(content, str):
            return content
        rich = []
        for block in blocks:
            btype = block.get("type")
            if btype == "text":
                rich.append({"type": "input_text", "text": block.get("text") or ""})
            elif btype == "image":
                part = _image_part(block)
                if part:
                    rich.append(part)
            elif btype == "document":
                rich.append(_document_part(block))
        if rich:
            return rich
        # строковая форма прочего содержимого
        texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
        return "\n".join(t for t in texts if t)
