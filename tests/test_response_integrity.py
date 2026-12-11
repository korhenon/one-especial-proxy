"""Response integrity regressions; all fixtures are local, with no service calls."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from one_especial_proxy.translate_response import (
    COMMENTARY_SIGNATURE,
    StreamTranslator,
    convert_non_stream,
    map_stop_reason,
)
from one_especial_proxy.upstream import UpstreamError


def event(name, **data):
    return {"event": name, "data": data}


def created():
    return event("response.created", response={"id": "resp_test", "model": "model_test"})


def response(output=None, **fields):
    return {
        "id": "resp_test", "model": "model_test", "status": "completed",
        "output": [] if output is None else output,
        "usage": {"input_tokens": 3, "output_tokens": 2}, **fields,
    }


def function(arguments="{}", **fields):
    return {
        "type": "function_call", "id": "fc_1", "call_id": "call_1",
        "name": "run_tool", "arguments": arguments, **fields,
    }


def message(content, **fields):
    return {"type": "message", "id": "msg_1", "content": content, **fields}


def decode(chunks):
    result = []
    for chunk in chunks:
        lines = chunk.strip().splitlines()
        result.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
    return result


def translate(events):
    translator = StreamTranslator()
    chunks = []
    for item in events:
        chunks.extend(translator.feed(item))
    chunks.extend(translator.finish())
    return decode(chunks)


def texts(events):
    return "".join(
        data["delta"]["text"] for name, data in events
        if name == "content_block_delta" and data["delta"]["type"] == "text_delta"
    )


def stop_reason(events):
    return next(data["delta"]["stop_reason"] for name, data in events if name == "message_delta")


class IntegrityAssertions(unittest.TestCase):
    def assert_stream_error(self, events):
        names = [name for name, _ in events]
        self.assertEqual(names.count("error"), 1)
        self.assertNotIn("message_delta", names)
        self.assertNotIn("message_stop", names)
        error = next(data for name, data in events if name == "error")
        self.assertEqual(error["error"]["type"], "api_error")

    def assert_conversion_error(self, upstream_response):
        with self.assertRaises(UpstreamError) as raised:
            convert_non_stream(upstream_response)
        self.assertEqual(raised.exception.status, 502)


class TestUnexpectedEOF(IntegrityAssertions):
    def test_empty_stream_is_error(self):
        self.assert_stream_error(translate([]))

    def test_partial_text_is_not_reported_as_success(self):
        events = translate([created(), event("response.output_text.delta", delta="partial")])
        self.assertEqual(texts(events), "partial")
        self.assert_stream_error(events)

    def test_partial_tool_is_not_closed_at_eof(self):
        events = translate([
            created(), event("response.output_item.added", output_index=0, item=function("")),
            event("response.function_call_arguments.delta", item_id="fc_1", output_index=0, delta='{"x":'),
        ])
        self.assert_stream_error(events)
        self.assertNotIn("content_block_stop", [name for name, _ in events])

    def test_done_item_without_terminal_response_is_still_error(self):
        events = translate([
            created(), event("response.output_item.done", output_index=0, item=function()),
        ])
        self.assert_stream_error(events)

    def test_finish_is_idempotent_after_error_or_success(self):
        for terminal in (
            event("response.completed", response=response()),
            event("error", message="failed"),
            event("response.failed", response={"error": {"message": "failed"}}),
        ):
            with self.subTest(terminal=terminal["event"]):
                translator = StreamTranslator()
                translator.feed(created())
                translator.feed(terminal)
                self.assertEqual(translator.finish(), [])
                self.assertEqual(translator.finish(), [])
        translator = StreamTranslator()
        self.assert_stream_error(decode(translator.finish()))
        self.assertEqual(translator.finish(), [])


class TestNonStreamTools(IntegrityAssertions):
    def test_invalid_arguments_are_never_replaced_by_empty_object(self):
        for arguments in (
            '{"x":', "", " ", None, {}, [], "[]", "null", "42", "true", '"text"',
            '{"x":NaN}', '{"x":Infinity}',
        ):
            with self.subTest(arguments=arguments):
                self.assert_conversion_error(response([function(arguments)]))

    def test_missing_arguments_are_not_an_empty_object(self):
        item = function()
        del item["arguments"]
        self.assert_conversion_error(response([item]))

    def test_explicit_empty_object_and_nested_input_are_preserved(self):
        for arguments in ("{}", '{"x":[1,{"ok":true}],"text":"Привет"}'):
            with self.subTest(arguments=arguments):
                result = convert_non_stream(response([function(arguments)]), {"run_tool": "original_tool"})
                self.assertEqual(result["content"][0]["input"], json.loads(arguments))
                self.assertEqual(result["content"][0]["name"], "original_tool")
                self.assertEqual(result["stop_reason"], "tool_use")

    def test_incomplete_tool_even_with_valid_json_cannot_execute(self):
        for status in ("incomplete", "in_progress", "failed"):
            with self.subTest(status=status):
                self.assert_conversion_error(response([function(status=status)], status="incomplete",
                                                      incomplete_details={"reason": "max_output_tokens"}))

    def test_missing_name_cannot_be_an_executable_tool(self):
        self.assert_conversion_error(response([function(name="")]))

    def test_valid_tool_does_not_hide_max_tokens(self):
        result = convert_non_stream(response(
            [function(status="completed")], status="incomplete",
            incomplete_details={"reason": "max_output_tokens"},
        ))
        self.assertEqual(result["stop_reason"], "max_tokens")


class TestStreamTools(IntegrityAssertions):
    def test_invalid_done_arguments_do_not_close_tool_block(self):
        for arguments in ('{"x":', "", "[]", "null", '{"x":NaN}'):
            for done_event in ("response.output_item.done", "response.function_call_arguments.done"):
                with self.subTest(arguments=arguments, done_event=done_event):
                    done = (event(done_event, output_index=0, item=function(arguments))
                            if done_event == "response.output_item.done"
                            else event(done_event, item_id="fc_1", output_index=0, arguments=arguments))
                    events = translate([
                        created(), event("response.output_item.added", output_index=0, item=function("")),
                        event("response.function_call_arguments.delta", item_id="fc_1", output_index=0,
                              delta=arguments), done,
                        event("response.completed", response=response([function(arguments)])),
                    ])
                    self.assert_stream_error(events)
                    self.assertNotIn("content_block_stop", [name for name, _ in events])

    def test_incomplete_terminal_tool_is_error(self):
        for item in (function('{"x":'), function("{}", status="incomplete")):
            with self.subTest(item=item):
                events = translate([
                    created(), event("response.output_item.added", output_index=0, item=function("")),
                    event("response.incomplete", response=response(
                        [item], status="incomplete", incomplete_details={"reason": "max_output_tokens"},
                    )),
                ])
                self.assert_stream_error(events)
                self.assertNotIn("content_block_stop", [name for name, _ in events])

    def test_terminal_cannot_silently_drop_an_unfinished_call(self):
        events = translate([
            created(), event("response.output_item.added", output_index=0, item=function("")),
            event("response.completed", response=response()),
        ])
        self.assert_stream_error(events)

    def test_terminal_snapshot_can_complete_a_missing_argument_suffix(self):
        events = translate([
            created(), event("response.output_item.added", output_index=0, item=function("")),
            event("response.function_call_arguments.delta", item_id="fc_1", output_index=0, delta='{"x":'),
            event("response.completed", response=response([function('{"x":1}')])),
        ])
        fragments = [data["delta"]["partial_json"] for name, data in events
                     if name == "content_block_delta" and data["delta"]["type"] == "input_json_delta"]
        self.assertEqual("".join(fragments), '{"x":1}')
        self.assertEqual(stop_reason(events), "tool_use")
        self.assertEqual([name for name, _ in events].count("content_block_stop"), 1)

    def test_terminal_snapshot_cannot_change_already_streamed_arguments(self):
        events = translate([
            created(), event("response.output_item.added", output_index=0, item=function("")),
            event("response.function_call_arguments.delta", item_id="fc_1", output_index=0, delta='{"x":1}'),
            event("response.completed", response=response([function('{"x":2}')])),
        ])
        self.assert_stream_error(events)

    def test_late_item_id_alias_does_not_create_duplicate_calls(self):
        added = function("")
        del added["id"]
        events = translate([
            created(), event("response.output_item.added", output_index=0, item=added),
            event("response.function_call_arguments.delta", item_id="fc_1", output_index=0, delta="{}"),
            event("response.function_call_arguments.done", item_id="fc_1", arguments="{}"),
            event("response.output_item.done", item=function()),
            event("response.completed", response=response([function()])),
        ])
        self.assertEqual(stop_reason(events), "tool_use")
        self.assertEqual([name for name, _ in events].count("content_block_start"), 1)

    def test_message_events_are_deferred_until_tool_block_closes(self):
        text_item = message([{"type": "output_text", "text": "after tool"}])
        events = translate([
            created(), event("response.output_item.added", output_index=0, item=function("")),
            event("response.output_item.added", output_index=1, item=message([])),
            event("response.output_text.delta", output_index=1, item_id="msg_1", delta="after tool"),
            event("response.output_item.done", output_index=1, item=text_item),
            event("response.output_item.done", output_index=0, item=function()),
            event("response.completed", response=response([function(), text_item])),
        ])
        self.assertEqual(texts(events), "after tool")
        open_block = None
        for name, data in events:
            if name == "content_block_start":
                self.assertIsNone(open_block)
                open_block = data["index"]
            elif name == "content_block_stop":
                self.assertEqual(open_block, data["index"])
                open_block = None
        self.assertIsNone(open_block)


class TestRefusals(IntegrityAssertions):
    refusal = "I cannot help with that request."

    def refusal_message(self, **fields):
        return message([{"type": "refusal", "refusal": self.refusal}], **fields)

    def test_nonstream_refusal_preserves_text_and_stop_reason(self):
        result = convert_non_stream(response([self.refusal_message()]))
        self.assertEqual(result["content"], [{"type": "text", "text": self.refusal}])
        self.assertEqual(result["stop_reason"], "refusal")

    def test_refusal_is_not_commentary_thinking(self):
        item = self.refusal_message(phase="commentary")
        result = convert_non_stream(response([item]))
        self.assertEqual(result["content"][0]["type"], "text")
        events = translate([created(), event("response.completed", response=response([item]))])
        self.assertEqual(texts(events), self.refusal)
        self.assertEqual(stop_reason(events), "refusal")
        self.assertFalse(any(name == "content_block_start" and data["content_block"]["type"] == "thinking"
                             for name, data in events))

    def test_stream_refusal_delta_done_and_final_snapshot_are_not_duplicated(self):
        part = {"type": "refusal", "refusal": self.refusal}
        events = translate([
            created(), event("response.output_item.added", output_index=0, item=message([])),
            event("response.content_part.added", item_id="msg_1", output_index=0, content_index=0,
                  part={"type": "refusal", "refusal": ""}),
            event("response.refusal.delta", item_id="msg_1", output_index=0, content_index=0,
                  delta=self.refusal[:10]),
            event("response.refusal.delta", item_id="msg_1", output_index=0, content_index=0,
                  delta=self.refusal[10:]),
            event("response.refusal.done", item_id="msg_1", output_index=0, content_index=0,
                  refusal=self.refusal),
            event("response.content_part.done", item_id="msg_1", output_index=0, content_index=0, part=part),
            event("response.output_item.done", output_index=0, item=self.refusal_message()),
            event("response.completed", response=response([self.refusal_message()])),
        ])
        self.assertEqual(texts(events), self.refusal)
        self.assertEqual(stop_reason(events), "refusal")

    def test_refusal_fallbacks_without_deltas(self):
        for fallback in (
            event("response.refusal.done", output_index=0, item_id="msg_1", refusal=self.refusal),
            event("response.content_part.done", output_index=0, item_id="msg_1",
                  part={"type": "refusal", "refusal": self.refusal}),
            event("response.output_item.done", output_index=0, item=self.refusal_message()),
        ):
            with self.subTest(fallback=fallback["event"]):
                events = translate([
                    created(), event("response.output_item.added", output_index=0, item=message([])),
                    fallback, event("response.completed", response=response([self.refusal_message()])),
                ])
                self.assertEqual(texts(events), self.refusal)
                self.assertEqual(stop_reason(events), "refusal")

    def test_terminal_only_refusal_preserves_identity_and_text(self):
        events = translate([event("response.completed", response=response([self.refusal_message()]))])
        self.assertEqual(events[0][1]["message"]["id"], "resp_test")
        self.assertEqual(events[0][1]["message"]["model"], "model_test")
        self.assertEqual(texts(events), self.refusal)
        self.assertEqual(stop_reason(events), "refusal")

    def test_mixed_text_and_refusal_parts_are_both_preserved(self):
        item = message([{"type": "output_text", "text": "Explanation. "},
                        {"type": "refusal", "refusal": self.refusal}])
        events = translate([
            created(), event("response.output_item.added", output_index=0, item=message([])),
            event("response.output_text.delta", output_index=0, item_id="msg_1", content_index=0,
                  delta="Explanation. "),
            event("response.output_item.done", output_index=0, item=item),
            event("response.completed", response=response([item])),
        ])
        self.assertEqual(texts(events), "Explanation. " + self.refusal)
        self.assertEqual(stop_reason(events), "refusal")
        result = convert_non_stream(response([item]))
        self.assertEqual("".join(block["text"] for block in result["content"]), texts(events))

    def test_refusal_and_content_filter_override_tool_stop_reason(self):
        for terminal_response in (
            response([function(), self.refusal_message()]),
            response([function()], status="incomplete", incomplete_details={"reason": "content_filter"}),
        ):
            with self.subTest(response=terminal_response):
                self.assertEqual(convert_non_stream(terminal_response)["stop_reason"], "refusal")
                self.assertEqual(stop_reason(translate([
                    created(), event("response.incomplete" if terminal_response["status"] == "incomplete"
                                     else "response.completed", response=terminal_response),
                ])), "refusal")


class TestReasoningFallbacks(IntegrityAssertions):
    def test_terminal_only_reasoning_summary_and_signature_are_preserved(self):
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": [{"text": "summary"}],
                     "encrypted_content": "encrypted_signature"}
        events = translate([created(), event("response.completed", response=response([reasoning]))])
        thinking = [data["delta"]["thinking"] for name, data in events
                    if name == "content_block_delta" and data["delta"]["type"] == "thinking_delta"]
        signatures = [data["delta"]["signature"] for name, data in events
                      if name == "content_block_delta" and data["delta"]["type"] == "signature_delta"]
        self.assertEqual(thinking, ["summary"])
        self.assertEqual(signatures, ["encrypted_signature"])
        self.assertEqual(stop_reason(events), "end_turn")

    def test_terminal_only_signature_is_preserved_without_synthetic_thinking_text(self):
        reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": "signature_only"}
        events = translate([created(), event("response.completed", response=response([reasoning]))])
        deltas = [data["delta"] for name, data in events if name == "content_block_delta"]
        self.assertEqual(deltas, [{"type": "signature_delta", "signature": "signature_only"}])

    def test_reasoning_content_fallback_has_stream_nonstream_parity(self):
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "content": [
            {"type": "summary_text", "text": "first "}, {"type": "text", "text": "second"},
            {"type": "ignored", "text": "not reasoning"},
        ], "encrypted_content": "signature"}
        result = convert_non_stream(response([reasoning]))
        self.assertEqual(result["content"], [{"type": "thinking", "thinking": "first second",
                                              "signature": "signature"}])
        events = translate([created(), event("response.completed", response=response([reasoning]))])
        thinking = "".join(data["delta"]["thinking"] for name, data in events
                           if name == "content_block_delta" and data["delta"]["type"] == "thinking_delta")
        self.assertEqual(thinking, result["content"][0]["thinking"])

    def test_done_reasoning_is_not_duplicated_by_terminal_snapshot(self):
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": [{"text": "summary"}],
                     "encrypted_content": "signature"}
        events = translate([
            created(), event("response.output_item.added", output_index=0,
                             item={"type": "reasoning", "id": "rs_1"}),
            event("response.reasoning_summary_text.delta", item_id="rs_1", output_index=0, delta="summary"),
            event("response.output_item.done", output_index=0, item=reasoning),
            event("response.completed", response=response([reasoning])),
        ])
        thinking = [data["delta"]["thinking"] for name, data in events
                    if name == "content_block_delta" and data["delta"]["type"] == "thinking_delta"]
        signatures = [data["delta"]["signature"] for name, data in events
                      if name == "content_block_delta" and data["delta"]["type"] == "signature_delta"]
        self.assertEqual(thinking, ["summary"])
        self.assertEqual(signatures, ["signature"])

    def test_terminal_completes_reasoning_that_has_no_item_done(self):
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": [{"text": "summary"}],
                     "encrypted_content": "final_signature"}
        events = translate([
            created(), event("response.output_item.added", output_index=0,
                             item={"type": "reasoning", "id": "rs_1"}),
            event("response.reasoning_summary_text.delta", item_id="rs_1", output_index=0, delta="summary"),
            event("response.completed", response=response([reasoning])),
        ])
        thinking = [data["delta"]["thinking"] for name, data in events
                    if name == "content_block_delta" and data["delta"]["type"] == "thinking_delta"]
        signatures = [data["delta"]["signature"] for name, data in events
                      if name == "content_block_delta" and data["delta"]["type"] == "signature_delta"]
        self.assertEqual(thinking, ["summary"])
        self.assertEqual(signatures, ["final_signature"])


class TestTerminalFailures(IntegrityAssertions):
    def test_explicit_failure_never_emits_success_stop(self):
        events = translate([
            created(), event("response.output_item.added", output_index=0, item=function("")),
            event("response.failed", response={"status": "failed", "error": {"message": "upstream failed"}}),
            event("response.completed", response=response()),
        ])
        self.assert_stream_error(events)
        self.assertNotIn("content_block_stop", [name for name, _ in events])

    def test_failed_or_nonterminal_response_is_rejected(self):
        for status in ("failed", "cancelled", "in_progress", "queued"):
            with self.subTest(status=status):
                bad = response(status=status)
                self.assert_conversion_error(bad)
                self.assert_stream_error(translate([created(), event("response.completed", response=bad)]))

    def test_terminal_response_with_error_is_rejected(self):
        bad = response(error={"message": "upstream failure"})
        self.assert_conversion_error(bad)
        self.assert_stream_error(translate([created(), event("response.completed", response=bad)]))

    def test_missing_terminal_response_payload_is_rejected(self):
        self.assert_stream_error(translate([created(), event("response.completed")]))

    def test_incomplete_without_stop_reason_is_not_successful_end_turn(self):
        bad = response(status="incomplete")
        self.assert_conversion_error(bad)
        self.assert_stream_error(translate([created(), event("response.incomplete", response=bad)]))

    def test_unknown_incomplete_reason_is_not_successful_end_turn(self):
        bad = response(status="incomplete", incomplete_details={"reason": "unknown"})
        self.assert_conversion_error(bad)
        self.assert_stream_error(translate([created(), event("response.incomplete", response=bad)]))

    def test_incomplete_details_override_generic_completed_stop_reason(self):
        limited = response(status="incomplete", stop_reason="stop",
                           incomplete_details={"reason": "max_output_tokens"})
        self.assertEqual(convert_non_stream(limited)["stop_reason"], "max_tokens")
        self.assertEqual(stop_reason(translate([
            created(), event("response.incomplete", response=limited),
        ])), "max_tokens")

    def test_stop_reason_precedence(self):
        for raw, expected in (("content_filter", "refusal"), ("refusal", "refusal"),
                              ("max_output_tokens", "max_tokens"), ("max_tokens", "max_tokens"),
                              ("model_context_window_exceeded", "model_context_window_exceeded")):
            with self.subTest(raw=raw):
                self.assertEqual(map_stop_reason(raw, True), expected)

    def test_commentary_signature_is_emitted_for_safe_replay(self):
        item = message([{"type": "output_text", "text": "status update"}], phase="commentary")
        events = translate([
            created(), event("response.output_item.added", output_index=0, item=message([], phase="commentary")),
            event("response.output_text.delta", item_id="msg_1", output_index=0, delta="status update"),
            event("response.output_item.done", output_index=0, item=item),
            event("response.completed", response=response([item])),
        ])
        signatures = [data["delta"]["signature"] for name, data in events
                      if name == "content_block_delta" and data["delta"]["type"] == "signature_delta"]
        self.assertEqual(signatures, [COMMENTARY_SIGNATURE])
        self.assertEqual(texts(events), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
