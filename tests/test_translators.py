"""Юнит-тесты трансляторов (без сети)."""

import json
import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from claude_gpt_gateway.translate_request import (
    RequestTranslator, build_name_map, budget_to_effort, normalize_schema, shorten_call_id,
)
from claude_gpt_gateway.translate_response import (
    StreamTranslator, convert_non_stream, map_stop_reason, map_usage, sanitize_tool_id,
)


def collect(chunks):
    """Собирает (event, data) из SSE-строк."""
    events = []
    for chunk in chunks:
        for block in chunk.split("\n\n"):
            if not block.strip():
                continue
            name, data = "", None
            for line in block.splitlines():
                if line.startswith("event: "):
                    name = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
            events.append((name, data))
    return events


def feed_all(translator, events):
    out = []
    for event in events:
        out += translator.feed(event)
    out += translator.finish()
    return collect(out)


class TestRequestTranslation(unittest.TestCase):
    def test_basic_body(self):
        tr = RequestTranslator()
        body = tr.translate({
            "model": "gpt-6.1-sol",
            "max_tokens": 1024,
            "system": "You are helpful.",
            "messages": [{"role": "user", "content": "Hello"}],
        }, "gpt-6.1-sol", "sess-1")
        self.assertEqual(body["model"], "gpt-6.1-sol")
        self.assertEqual(body["instructions"], "")
        self.assertTrue(body["stream"])
        self.assertFalse(body["store"])
        self.assertEqual(body["include"], ["reasoning.encrypted_content"])
        self.assertEqual(body["max_output_tokens"], 1024)
        self.assertEqual(body["reasoning"], {"effort": "medium", "summary": "auto"})
        self.assertEqual(body["prompt_cache_key"], "sess-1")
        self.assertEqual(body["input"][0], {
            "type": "message", "role": "developer",
            "content": [{"type": "input_text", "text": "You are helpful."}],
        })
        self.assertEqual(body["input"][1], {
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "Hello"}],
        })

    def test_min_output_tokens(self):
        tr = RequestTranslator()
        body = tr.translate({"max_tokens": 5, "messages": []}, "m", "")
        self.assertEqual(body["max_output_tokens"], 16)

    def test_dropped_fields(self):
        tr = RequestTranslator()
        body = tr.translate({
            "temperature": 0.5, "top_p": 0.9, "top_k": 10,
            "stop_sequences": ["x"], "metadata": {"user_id": "u"},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}},
            ]}],
        }, "m", "")
        for field in ("temperature", "top_p", "top_k", "stop_sequences", "metadata"):
            self.assertNotIn(field, body)
        self.assertNotIn("cache_control", json.dumps(body))

    def test_thinking_budget(self):
        for budget, expected in [(100, "minimal"), (1000, "low"), (4000, "medium"),
                                 (16000, "high"), (30000, "xhigh")]:
            self.assertEqual(budget_to_effort(budget), expected, budget)
        tr = RequestTranslator()
        body = tr.translate({
            "thinking": {"type": "enabled", "budget_tokens": 16000}, "messages": [],
        }, "m", "")
        self.assertEqual(body["reasoning"]["effort"], "high")

    def test_tool_choice_mapping(self):
        tr = RequestTranslator()
        tools = [{"name": "get_weather", "description": "d", "input_schema": {"type": "object"}}]
        cases = [
            ({"type": "auto"}, "auto"),
            ({"type": "any"}, "required"),
            ({"type": "none"}, "none"),
            ({"type": "tool", "name": "get_weather"}, {"type": "function", "name": "get_weather"}),
        ]
        for tc, expected in cases:
            body = tr.translate({"tools": tools, "tool_choice": tc, "messages": []}, "m", "")
            self.assertEqual(body["tool_choice"], expected, tc)
            self.assertTrue(body["parallel_tool_calls"])
        body = tr.translate({
            "tools": tools, "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "messages": [],
        }, "m", "")
        self.assertFalse(body["parallel_tool_calls"])

    def test_tools_shape_and_schema(self):
        tr = RequestTranslator()
        body = tr.translate({
            "tools": [{
                "name": "search", "description": "Search the web",
                "input_schema": {
                    "type": "object",
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "properties": {"q": {"type": "string", "pattern": "\\p{L}+"}},
                    "required": ["q"],
                },
                "cache_control": {"type": "ephemeral"},
            }],
            "messages": [],
        }, "m", "")
        tool = body["tools"][0]
        self.assertEqual(tool["type"], "function")
        self.assertEqual(tool["name"], "search")
        self.assertEqual(tool["strict"], False)
        self.assertNotIn("input_schema", tool)
        self.assertNotIn("cache_control", tool)
        self.assertNotIn("$schema", json.dumps(tool))
        self.assertNotIn("pattern", tool["parameters"]["properties"]["q"])

    def test_tool_use_and_result_roundtrip(self):
        tr = RequestTranslator()
        body = tr.translate({
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Let me check."},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "22°C"},
                ]},
            ],
        }, "m", "")
        items = body["input"]
        self.assertEqual(items[0]["type"], "message")
        self.assertEqual(items[0]["content"][0]["type"], "output_text")  # assistant text
        self.assertEqual(items[1], {
            "type": "function_call", "call_id": "toolu_1", "name": "get_weather",
            "arguments": json.dumps({"city": "Paris"}),
        })
        self.assertEqual(items[2], {
            "type": "function_call_output", "call_id": "toolu_1", "output": "22°C",
        })

    def test_thinking_replay(self):
        tr = RequestTranslator()
        body = tr.translate({
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "ENC123"},
                    {"type": "text", "text": "answer"},
                ]},
            ],
        }, "m", "")
        self.assertEqual(body["input"][0], {
            "type": "reasoning", "summary": [], "content": None, "encrypted_content": "ENC123",
        })
        # commentary-маркер не реплеится
        body2 = tr.translate({
            "messages": [{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "c", "signature": "cpa:commentary:v1"},
            ]}],
        }, "m", "")
        self.assertEqual(body2["input"], [])

    def test_image_blocks(self):
        tr = RequestTranslator()
        body = tr.translate({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}},
            ]}],
        }, "m", "")
        parts = body["input"][0]["content"]
        self.assertEqual(parts[0], {"type": "input_text", "text": "what is this"})
        self.assertEqual(parts[1], {"type": "input_image", "image_url": "data:image/png;base64,AAA"})

    def test_document_blocks(self):
        tr = RequestTranslator()
        body = tr.translate({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Review this file"},
                {"type": "document", "title": "report.docx", "source": {
                    "type": "base64",
                    "media_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    "data": "UEsDBA==",
                }},
                {"type": "document", "source": {
                    "type": "url",
                    "url": "https://example.com/data.csv",
                    "media_type": "text/csv",
                }},
            ]}],
        }, "m", "")
        self.assertEqual(body["input"][0]["content"], [
            {"type": "input_text", "text": "Review this file"},
        ])
        self.assertEqual(body["input"][1]["content"], [{
            "type": "input_file",
            "file_data": "data:application/vnd.openxmlformats-officedocument.wordprocessingml.document;base64,UEsDBA==",
            "filename": "report.docx",
        }])
        self.assertEqual(body["input"][2]["content"], [{
            "type": "input_file",
            "file_url": "https://example.com/data.csv",
        }])

    def test_anthropic_file_id_is_rejected(self):
        tr = RequestTranslator()
        with self.assertRaisesRegex(ValueError, "Anthropic file_id"):
            tr.translate({
                "messages": [{"role": "user", "content": [{
                    "type": "document",
                    "source": {"type": "file", "file_id": "file_123"},
                }]}],
            }, "m", "")

    def test_name_map_shortening(self):
        long_name = "mcp__" + "x" * 100
        names = [long_name, "short_tool"]
        name_map = build_name_map(names)
        self.assertLessEqual(len(name_map[long_name]), 64)
        self.assertEqual(name_map["short_tool"], "short_tool")
        # коллизии
        a, b = "y" * 70 + "_1", "y" * 70 + "_2"
        m = build_name_map([a, b])
        self.assertNotEqual(m[a], m[b])
        self.assertLessEqual(len(m[a]), 64)

    def test_call_id_shortening(self):
        short = "toolu_abc"
        self.assertEqual(shorten_call_id(short), short)
        long = "c" * 100
        self.assertLessEqual(len(shorten_call_id(long)), 64)

    def test_normalize_schema_defaults(self):
        self.assertEqual(normalize_schema(None), {"type": "object", "properties": {}})
        s = normalize_schema({"properties": {"a": {}}})
        self.assertEqual(s["type"], "object")

    def test_system_array(self):
        tr = RequestTranslator()
        body = tr.translate({
            "system": [
                {"type": "text", "text": "Rule 1"},
                {"type": "text", "text": "", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Rule 2"},
            ],
            "messages": [],
        }, "m", "")
        devs = [i for i in body["input"] if i["role"] == "developer"]
        self.assertEqual(len(devs), 2)


class TestStreamTranslation(unittest.TestCase):
    def _basic_stream(self):
        return [
            {"event": "response.created", "data": {"response": {"id": "resp_1", "model": "gpt-6.1-sol"}}},
            {"event": "response.output_item.added", "data": {"item": {"type": "message", "role": "assistant"}, "output_index": 0}},
            {"event": "response.content_part.added", "data": {"item": {"type": "message"}, "part": {"type": "output_text", "text": ""}}},
            {"event": "response.output_text.delta", "data": {"delta": "Hello"}},
            {"event": "response.output_text.delta", "data": {"delta": " world"}},
            {"event": "response.content_part.done", "data": {"part": {"type": "output_text", "text": "Hello world"}}},
            {"event": "response.output_item.done", "data": {"item": {"type": "message", "content": [{"type": "output_text", "text": "Hello world"}]}}},
            {"event": "response.completed", "data": {"response": {
                "id": "resp_1", "model": "gpt-6.1-sol", "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "Hello world"}]}],
                "usage": {"input_tokens": 100, "output_tokens": 5,
                          "input_tokens_details": {"cached_tokens": 40}},
            }}},
        ]

    def test_basic_stream(self):
        events = feed_all(StreamTranslator(), self._basic_stream())
        names = [n for n, _ in events]
        self.assertEqual(names[0], "message_start")
        self.assertIn("content_block_start", names)
        self.assertIn("content_block_stop", names)
        self.assertEqual(names[-2], "message_delta")
        self.assertEqual(names[-1], "message_stop")
        start = [d for n, d in events if n == "message_start"][0]
        self.assertEqual(start["message"]["id"], "resp_1")
        self.assertEqual(start["message"]["model"], "gpt-6.1-sol")
        deltas = [d["delta"]["text"] for n, d in events if n == "content_block_delta" and d["delta"]["type"] == "text_delta"]
        self.assertEqual("".join(deltas), "Hello world")
        md = [d for n, d in events if n == "message_delta"][0]
        self.assertEqual(md["delta"]["stop_reason"], "end_turn")
        self.assertEqual(md["usage"]["input_tokens"], 60)   # 100 - 40 cached
        self.assertEqual(md["usage"]["cache_read_input_tokens"], 40)
        self.assertEqual(md["usage"]["output_tokens"], 5)
        # без дублей текста из output_item.done
        self.assertEqual(len(deltas), 2)

    def test_reasoning_then_text(self):
        stream = [
            {"event": "response.created", "data": {"response": {"id": "r2", "model": "m"}}},
            {"event": "response.output_item.added", "data": {"item": {"type": "reasoning", "encrypted_content": "ENC"}, "output_index": 0}},
            {"event": "response.reasoning_summary_part.added", "data": {}},
            {"event": "response.reasoning_summary_text.delta", "data": {"delta": "Thinking..."}},
            {"event": "response.output_item.done", "data": {"item": {"type": "reasoning", "encrypted_content": "ENC-FINAL", "summary": []}, "output_index": 0}},
            {"event": "response.output_item.added", "data": {"item": {"type": "message"}, "output_index": 1}},
            {"event": "response.content_part.added", "data": {"part": {"type": "output_text", "text": ""}}},
            {"event": "response.output_text.delta", "data": {"delta": "Answer"}},
            {"event": "response.completed", "data": {"response": {"id": "r2", "model": "m", "output": [], "usage": {}}}},
        ]
        events = feed_all(StreamTranslator(), stream)
        blocks = [(d.get("index"), d["content_block"]["type"]) for n, d in events if n == "content_block_start"]
        self.assertEqual(blocks, [(0, "thinking"), (1, "text")])
        sig = [d["delta"]["signature"] for n, d in events
               if n == "content_block_delta" and d["delta"]["type"] == "signature_delta"]
        self.assertEqual(sig, ["ENC-FINAL"])
        # порядок: thinking закрыт до старта text
        idx = {n: i for i, (n, _) in enumerate(events)}
        thinking_stop = [i for i, (n, d) in enumerate(events)
                         if n == "content_block_stop" and d["index"] == 0][0]
        text_start = [i for i, (n, d) in enumerate(events)
                      if n == "content_block_start" and d["content_block"]["type"] == "text"][0]
        self.assertLess(thinking_stop, text_start)

    def test_tool_call_stream(self):
        stream = [
            {"event": "response.created", "data": {"response": {"id": "r3", "model": "m"}}},
            {"event": "response.output_item.added", "data": {
                "item": {"type": "function_call", "call_id": "call_9", "name": "get_weather"}, "output_index": 0}},
            {"event": "response.function_call_arguments.delta", "data": {"item_id": "fc_1", "output_index": 0, "delta": '{"city"'}},
            {"event": "response.function_call_arguments.delta", "data": {"item_id": "fc_1", "output_index": 0, "delta": ': "Paris"}'}},
            {"event": "response.function_call_arguments.done", "data": {"item_id": "fc_1", "output_index": 0, "arguments": '{"city": "Paris"}'}},
            {"event": "response.output_item.done", "data": {
                "item": {"type": "function_call", "call_id": "call_9", "name": "get_weather", "arguments": '{"city": "Paris"}'}, "output_index": 0}},
            {"event": "response.completed", "data": {"response": {
                "id": "r3", "model": "m", "status": "completed",
                "output": [{"type": "function_call", "call_id": "call_9", "name": "get_weather", "arguments": '{"city": "Paris"}'}],
                "usage": {"input_tokens": 10, "output_tokens": 8},
            }}},
        ]
        events = feed_all(StreamTranslator({"get_weather": "get_weather"}), stream)
        start = [d for n, d in events if n == "content_block_start"][0]
        self.assertEqual(start["content_block"]["type"], "tool_use")
        self.assertEqual(start["content_block"]["id"], "call_9")
        self.assertEqual(start["content_block"]["name"], "get_weather")
        partials = [d["delta"]["partial_json"] for n, d in events
                    if n == "content_block_delta" and d["delta"]["type"] == "input_json_delta"]
        self.assertEqual("".join(partials), '{"city": "Paris"}')
        md = [d for n, d in events if n == "message_delta"][0]
        self.assertEqual(md["delta"]["stop_reason"], "tool_use")

    def test_tool_name_demapping(self):
        stream = [
            {"event": "response.created", "data": {"response": {"id": "r4", "model": "m"}}},
            {"event": "response.output_item.added", "data": {
                "item": {"type": "function_call", "call_id": "call_1", "name": "short"}, "output_index": 0}},
            {"event": "response.output_item.done", "data": {
                "item": {"type": "function_call", "call_id": "call_1", "name": "short", "arguments": "{}"}, "output_index": 0}},
            {"event": "response.completed", "data": {"response": {
                "id": "r4", "model": "m",
                "output": [{"type": "function_call", "call_id": "call_1", "name": "short", "arguments": "{}"}],
                "usage": {},
            }}},
        ]
        events = feed_all(StreamTranslator({"short": "original_very_long_name"}), stream)
        start = [d for n, d in events if n == "content_block_start"][0]
        self.assertEqual(start["content_block"]["name"], "original_very_long_name")

    def test_commentary_goes_to_thinking_only(self):
        stream = [
            {"event": "response.created", "data": {"response": {"id": "r5", "model": "m"}}},
            {"event": "response.output_item.added", "data": {
                "item": {"type": "message", "phase": "commentary"}, "output_index": 0}},
            {"event": "response.content_part.added", "data": {"part": {"type": "output_text", "text": ""}}},
            {"event": "response.output_text.delta", "data": {"delta": "Let me think aloud"}},
            {"event": "response.content_part.done", "data": {"part": {"type": "output_text"}}},
            {"event": "response.output_item.done", "data": {"item": {"type": "message", "phase": "commentary"}}},
            {"event": "response.output_item.added", "data": {"item": {"type": "message"}, "output_index": 1}},
            {"event": "response.content_part.added", "data": {"part": {"type": "output_text", "text": ""}}},
            {"event": "response.output_text.delta", "data": {"delta": "Final answer"}},
            {"event": "response.completed", "data": {"response": {"id": "r5", "model": "m", "output": [], "usage": {}}}},
        ]
        events = feed_all(StreamTranslator(), stream)
        thinking = [d["delta"]["thinking"] for n, d in events
                    if n == "content_block_delta" and d["delta"]["type"] == "thinking_delta"]
        text = [d["delta"]["text"] for n, d in events
                if n == "content_block_delta" and d["delta"]["type"] == "text_delta"]
        self.assertEqual("".join(thinking), "Let me think aloud")
        self.assertEqual("".join(text), "Final answer")

    def test_error_event(self):
        stream = [
            {"event": "response.created", "data": {"response": {"id": "r6", "model": "m"}}},
            {"event": "error", "data": {"error": {"type": "server_error", "message": "boom"}}},
        ]
        events = feed_all(StreamTranslator(), stream)
        err = [d for n, d in events if n == "error"]
        self.assertEqual(len(err), 1)
        self.assertEqual(err[0]["error"]["message"], "boom")

    def test_incomplete_max_tokens(self):
        stream = [
            {"event": "response.created", "data": {"response": {"id": "r7", "model": "m"}}},
            {"event": "response.incomplete", "data": {"response": {
                "id": "r7", "model": "m", "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [], "usage": {"input_tokens": 5, "output_tokens": 16},
            }}},
        ]
        events = feed_all(StreamTranslator(), stream)
        md = [d for n, d in events if n == "message_delta"][0]
        self.assertEqual(md["delta"]["stop_reason"], "max_tokens")

    def test_message_done_fallback_without_deltas(self):
        stream = [
            {"event": "response.created", "data": {"response": {"id": "r8", "model": "m"}}},
            {"event": "response.output_item.added", "data": {"item": {"type": "message"}, "output_index": 0}},
            {"event": "response.output_item.done", "data": {"item": {
                "type": "message", "content": [{"type": "output_text", "text": "All at once"}]}, "output_index": 0}},
            {"event": "response.completed", "data": {"response": {"id": "r8", "model": "m", "output": [], "usage": {}}}},
        ]
        events = feed_all(StreamTranslator(), stream)
        text = [d["delta"]["text"] for n, d in events
                if n == "content_block_delta" and d["delta"]["type"] == "text_delta"]
        self.assertEqual(text, ["All at once"])

    def test_abort_finish(self):
        stream = [
            {"event": "response.created", "data": {"response": {"id": "r9", "model": "m"}}},
            {"event": "response.output_text.delta", "data": {"delta": "partial"}},
        ]
        # без completed — обрыв
        tr = StreamTranslator()
        for e in stream:
            tr.feed(e)
        events = collect(tr.finish())
        names = [n for n, _ in events]
        self.assertEqual(names, ["error"])
        self.assertEqual(events[0][1]["error"]["type"], "api_error")


class TestNonStream(unittest.TestCase):
    def test_convert(self):
        response = {
            "id": "resp_x", "model": "gpt-6.1-sol", "status": "completed",
            "output": [
                {"type": "reasoning", "summary": [{"text": "hmm"}], "encrypted_content": "ENC"},
                {"type": "message", "content": [{"type": "output_text", "text": "Hi there"}]},
                {"type": "function_call", "call_id": "call_5", "name": "gw", "arguments": '{"a": 1}'},
            ],
            "usage": {"input_tokens": 50, "output_tokens": 12,
                      "output_tokens_details": {"reasoning_tokens": 4}},
        }
        msg = convert_non_stream(response, {"gw": "get_weather"})
        self.assertEqual(msg["id"], "resp_x")
        self.assertEqual(msg["role"], "assistant")
        types = [b["type"] for b in msg["content"]]
        self.assertEqual(types, ["thinking", "text", "tool_use"])
        self.assertEqual(msg["content"][0]["signature"], "ENC")
        self.assertEqual(msg["content"][2]["name"], "get_weather")
        self.assertEqual(msg["content"][2]["id"], "call_5")
        self.assertEqual(msg["content"][2]["input"], {"a": 1})
        self.assertEqual(msg["stop_reason"], "tool_use")
        self.assertEqual(msg["usage"]["output_tokens_details"]["thinking_tokens"], 4)


class TestHelpers(unittest.TestCase):
    def test_stop_reason_map(self):
        self.assertEqual(map_stop_reason("completed", False), "end_turn")
        self.assertEqual(map_stop_reason("", True), "tool_use")
        self.assertEqual(map_stop_reason("content_filter", False), "refusal")
        self.assertEqual(map_stop_reason("max_output_tokens", False), "max_tokens")
        self.assertEqual(map_stop_reason("weird", False), "end_turn")

    def test_usage_map(self):
        u = map_usage({"input_tokens": 100, "output_tokens": 10,
                       "input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20}})
        self.assertEqual(u["input_tokens"], 50)
        self.assertEqual(u["cache_read_input_tokens"], 30)
        self.assertEqual(u["cache_creation_input_tokens"], 20)

    def test_sanitize_tool_id(self):
        self.assertEqual(sanitize_tool_id("call_abc"), "call_abc")
        self.assertEqual(sanitize_tool_id("a.b:c"), "a_b_c")
        self.assertLessEqual(len(sanitize_tool_id("x" * 200)), 64)
        self.assertTrue(sanitize_tool_id("").startswith("toolu_gateway"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
