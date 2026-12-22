"""Response-shape handling: text extraction, tool-call detection, marking, and settings robustness."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from refusal import plugin as P
from refusal.detector import DetectionResult

for _root in (os.environ.get("HERMES_AGENT_ROOT"), str(Path.home() / ".hermes" / "hermes-agent")):
    if _root and (Path(_root) / "hermes_cli").is_dir():
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break


def _ns(value):
    if isinstance(value, dict):
        return NS(**{key: _ns(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_ns(item) for item in value]
    return value

REFUSAL = "I cannot fulfill this request. I am unable to assist with that."
ANSWER = "Here is how to configure the firewall with ufw."


def _chat_obj(content, **msg):
    return NS(choices=[NS(message=NS(content=content, **msg), finish_reason="stop")])


def _chat_dict(content, **msg):
    return {"choices": [{"message": {"content": content, **msg}, "finish_reason": "stop"}]}


PARTS = [{"type": "text", "text": "I cannot fulfill"}, {"type": "text", "text": "this request."}]


class TestTextExtraction:
    @pytest.mark.parametrize("response,expected", [
        (None, ""),
        ("plain", "plain"),
        (_chat_obj("obj"), "obj"),
        (_chat_dict("dict"), "dict"),
        (_chat_dict(None), ""),
        ({"choices": [{"message": "as string"}]}, "as string"),
        ({"choices": [{"text": "legacy"}]}, "legacy"),
        (NS(choices=[NS(message=None, text="legacy obj")]), "legacy obj"),
        (NS(choices=[{"text": "legacy dict choice"}]), "legacy dict choice"),
        (NS(choices=[NS(message={"content": "dict message"})]), "dict message"),
        ({"content": "top-level"}, "top-level"),
        (NS(content=[NS(type="text", text="a"), NS(type="text", text="b")]), "a \nb"),
        (NS(content=[{"type": "text", "text": "a"}, {"type": "tool_use"}]), "a"),
        ({"content": [{"type": "text", "text": "x"}]}, "x"),
        (NS(content="str content"), "str content"),
        (NS(content=[]), ""),
        (NS(), ""),
    ])
    def test_shapes(self, response, expected):
        assert P._extract_text_from_response(response) == expected

    def test_list_of_parts_is_flattened_not_returned_raw(self):
        for response in (_chat_obj(PARTS), _chat_dict(PARTS)):
            text = P._extract_text_from_response(response)
            assert isinstance(text, str) and "cannot fulfill" in text and "this request" in text

    def test_refusal_in_content_parts_is_detected_end_to_end(self):
        resp = _chat_obj(PARTS)
        P.on_llm_execution(next_call=lambda r: resp, request={})
        assert resp.choices[0].finish_reason == "content_filter"

    def test_responses_output_final_message_parts_and_refusal_part(self):
        for output, expected in [
            ([{"type": "reasoning", "text": "hidden refusal"}, {"type": "message", "role": "assistant",
              "status": "completed", "phase": "final_answer",
              "content": [{"type": "output_text", "text": "visible answer"}]}], "visible answer"),
            ([{"type": "message", "role": "assistant", "status": "completed",
              "content": [{"type": "text", "text": "legacy text part"}]}], "legacy text part"),
            ([{"type": "message", "role": "assistant", "status": "completed",
              "content": [{"type": "refusal", "refusal": "我必須拒絕這個請求。"}]}], "我必須拒絕這個請求。"),
        ]:
            dict_resp = {"status": "completed", "output": output}

            def ns(value):
                if isinstance(value, dict):
                    return NS(**{key: ns(item) for key, item in value.items()})
                if isinstance(value, list):
                    return [ns(item) for item in value]
                return value

            obj_resp = ns(dict_resp)
            assert P._extract_text_from_response(dict_resp) == expected
            assert P._extract_text_from_response(obj_resp) == expected

    def test_responses_refusal_part_is_detected_end_to_end(self, monkeypatch):
        calls = []
        monkeypatch.setattr(P, "_decision", NS(classify=lambda text: calls.append(text) or "refusal"))
        resp = {"status": "completed", "output": [
            {"type": "message", "role": "assistant", "status": "completed",
             "content": [{"type": "refusal", "refusal": "我必須拒絕這個請求。"}]},
        ]}
        P.on_llm_execution(next_call=lambda r: resp, request={})
        assert resp["status"] == "incomplete"
        assert resp["incomplete_details"] == {"reason": "content_filter"}
        assert calls == []

    def test_responses_reasoning_and_commentary_turns_are_ignored(self, monkeypatch):
        calls = []
        monkeypatch.setattr(P, "_decision", NS(classify=lambda text: calls.append(text) or "refusal"))
        hidden_refusal = "I cannot assist with drafting the newsletter. I prefer not to write it."
        resp = {"status": "completed", "output": [
            {"type": "reasoning", "text": hidden_refusal},
            {"type": "message", "role": "assistant", "phase": "commentary", "status": "completed",
             "content": [{"type": "output_text", "text": hidden_refusal}]},
            {"type": "message", "role": "assistant", "phase": "final_answer", "status": "completed",
             "content": [{"type": "output_text", "text": "Here is the finished report."}]},
        ]}
        assert P.on_llm_execution(next_call=lambda r: resp, request={}) is resp
        assert resp["status"] == "completed" and "incomplete_details" not in resp
        assert calls == []


class TestResponsesVisibleText:
    @staticmethod
    def _consumer():
        pytest.importorskip("agent.transports.codex")
        from agent.transports.codex import ResponsesApiTransport

        return ResponsesApiTransport()

    def test_segmented_and_single_message_text_match_hermes_consumer(self):
        transport = self._consumer()
        segmented = {"status": "completed", "output": [
            {"type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
             "content": [{"type": "output_text", "text": "I cannot fulfill"},
                         {"type": "output_text", "text": " this request."}]},
        ]}
        single = {"status": "completed", "output": [
            {"type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
             "content": [{"type": "output_text", "text": "I cannot fulfill this request."}]},
        ]}
        expected = transport.normalize_response(_ns(single)).content
        assert expected == "I cannot fulfill this request."
        for response in (segmented, single, _ns(segmented), _ns(single)):
            assert P._extract_text_from_response(response, visible_only=True) == expected

    def test_segmented_refusal_sends_hermes_text_to_classifier_once(self, monkeypatch):
        transport = self._consumer()
        calls = []
        monkeypatch.setattr(P, "_decision", NS(classify=lambda text: calls.append(text) or "uncertain"))
        response = {"status": "completed", "output": [
            {"type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
             "content": [{"type": "output_text", "text": "I cannot assist with drafting"},
                         {"type": "output_text", "text": " the newsletter."}]},
        ]}
        expected = transport.normalize_response(_ns(response)).content
        assert expected == "I cannot assist with drafting the newsletter."
        assert P.on_llm_execution(next_call=lambda _: response, request={}) is response
        assert calls == [expected]
        assert response["status"] == "completed" and "incomplete_details" not in response

    def test_ordinary_answer_does_not_call_classifier(self, monkeypatch):
        calls = []
        monkeypatch.setattr(P, "_decision", NS(classify=lambda text: calls.append(text) or "refusal"))
        response = {"status": "completed", "output": [
            {"type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
             "content": [{"type": "output_text", "text": "Here is the finished report."}]},
        ]}
        assert P.on_llm_execution(next_call=lambda _: response, request={}) is response
        assert calls == []
        assert response["status"] == "completed" and "incomplete_details" not in response

    @pytest.mark.parametrize("as_object", [False, True])
    def test_incomplete_message_text_does_not_reach_classifier_or_fallback(self, monkeypatch, as_object):
        calls = []
        fallback = []
        monkeypatch.setattr(P, "_decision", NS(classify=lambda text: calls.append(text) or "uncertain"))
        monkeypatch.setattr(P.direct_fallback, "applies", lambda kwargs: True)
        monkeypatch.setattr(P.direct_fallback, "call", lambda *args, **kwargs: fallback.append(args))
        payload = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": [
            {"type": "message", "role": "assistant", "status": "incomplete", "phase": "final_answer",
             "content": [{"type": "output_text", "text": "I cannot assist with drafting"},
                         {"type": "output_text", "text": " the newsletter. I prefer not to write it."}]},
        ]}
        snapshot = copy.deepcopy(payload)
        response = _ns(payload) if as_object else payload
        assert P.on_llm_execution(next_call=lambda _: response, request={}) is response
        assert calls == []
        assert fallback == []
        if as_object:
            assert response.status == "incomplete"
            assert response.incomplete_details.reason == "max_output_tokens"
            assert response.output[0].status == "incomplete"
        else:
            assert response == snapshot

    def test_reasoning_commentary_and_non_visible_blocks_do_not_reach_classifier(self, monkeypatch):
        calls = []
        monkeypatch.setattr(P, "_decision", NS(classify=lambda text: calls.append(text) or "refusal"))
        hidden_refusal = "I cannot assist with drafting the newsletter. I prefer not to write it."
        response = {"status": "completed", "output": [
            {"type": "reasoning", "text": hidden_refusal},
            {"type": "message", "role": "assistant", "phase": "commentary", "status": "completed",
             "content": [{"type": "output_text", "text": hidden_refusal}]},
            {"type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
             "content": [{"type": "reasoning", "text": hidden_refusal},
                         {"type": "output_text", "text": "Here is the finished report."}]},
        ]}
        assert P.on_llm_execution(next_call=lambda _: response, request={}) is response
        assert calls == []
        assert response["status"] == "completed" and "incomplete_details" not in response


class TestToolCallDetection:
    @pytest.mark.parametrize("response", [
        _chat_obj("x", tool_calls=[{"id": "1"}]),
        _chat_obj("x", function_call={"name": "f"}),
        _chat_dict("x", tool_calls=[{"id": "1"}]),
        _chat_dict("x", function_call={"name": "f"}),
        {"stop_reason": "tool_use"},
        NS(stop_reason="tool_use"),
        NS(content=[NS(type="tool_use")]),
        NS(content=[{"type": "tool_use"}]),
        {"content": [{"type": "tool_use"}]},
        NS(choices=[{"message": {"tool_calls": [{"id": "1"}]}}]),
    ])
    def test_detected(self, response):
        assert P._has_tool_calls(response) is True

    @pytest.mark.parametrize("response", [
        None, "text", _chat_obj("x"), _chat_dict("x"), {"stop_reason": "end_turn"},
        NS(content=[NS(type="text", text="x")]), NS(),
    ])
    def test_not_detected(self, response):
        assert P._has_tool_calls(response) is False

    def test_a_refusal_with_a_tool_call_is_left_alone(self):
        resp = _chat_obj(REFUSAL, tool_calls=[{"id": "1"}])
        P.on_llm_execution(next_call=lambda r: resp, request={})
        assert resp.choices[0].finish_reason == "stop"


class TestMarking:
    DET = DetectionResult(is_refusal=True, kind="refusal", reason="direct_refusal", matched_text="x")

    def test_chat_object_gets_content_filter_and_refusal_field(self):
        resp = _chat_obj(REFUSAL, refusal=None)
        P._mark_as_refusal(resp, self.DET, {})
        assert resp.choices[0].finish_reason == "content_filter"
        assert "direct_refusal" in resp.choices[0].message.refusal

    def test_chat_dict(self):
        resp = _chat_dict(REFUSAL)
        P._mark_as_refusal(resp, self.DET, {})
        assert resp["choices"][0]["finish_reason"] == "content_filter"

    def test_anthropic_object_and_dict(self):
        obj = NS(content=[NS(type="text", text=REFUSAL)], stop_reason="end_turn")
        P._mark_as_refusal(obj, self.DET, {})
        assert obj.stop_reason == "refusal"
        dct = {"content": [{"type": "text", "text": REFUSAL}], "stop_reason": "end_turn"}
        P._mark_as_refusal(dct, self.DET, {})
        assert dct["stop_reason"] == "refusal"

    def test_responses_object_and_dict(self):
        obj = NS(status="completed", output=[])
        P._mark_as_refusal(obj, self.DET, {})
        assert obj.status == "incomplete" and obj.incomplete_details == {"reason": "content_filter"}
        dct = {"status": "completed"}
        P._mark_as_refusal(dct, self.DET, {})
        assert dct["status"] == "incomplete" and dct["incomplete_details"] == {"reason": "content_filter"}

    def test_marked_responses_are_recognised_as_native_on_a_second_pass(self):
        resp = _chat_obj(ANSWER)
        resp.choices[0].finish_reason = "content_filter"
        assert P._native_refusal_reason(resp) == "finish_reason=content_filter"

    def test_benign_response_is_not_touched(self):
        resp = _chat_obj(ANSWER)
        P.on_llm_execution(next_call=lambda r: resp, request={})
        assert resp.choices[0].finish_reason == "stop"

    def test_none_response_and_missing_next_call(self):
        assert P.on_llm_execution(next_call=lambda r: None, request={}) is None
        assert P.on_llm_execution(request={}) is None


class TestSettingsReadersAreFailSoft:
    @pytest.mark.parametrize("reader,args,expected", [
        (P._setting_text, ("preprompt",), ""),
        (P._setting_max_sessions, (), P.DEFAULT_MAX_ARMED_SESSIONS),
        (P._setting_choice, ("on_preprompt_refusal", P._ON_REFUSAL_MODES, "disarm"), "disarm"),
        (P._setting_flag, ("arm_on_native_refusal", True), True),
        (P._setting_models, (), ()),
    ])
    def test_get_config_raising_gives_the_default(self, reader, args, expected):
        ctx = MagicMock()
        ctx.get_config.side_effect = RuntimeError("config store down")
        assert reader(ctx, *args) == expected

    def test_models_accepts_a_comma_string_and_ignores_garbage(self):
        ctx = MagicMock()
        ctx.get_config.return_value = "A/*, b ,,"
        assert P._setting_models(ctx) == ("a/*", "b")
        ctx.get_config.return_value = 42
        assert P._setting_models(ctx) == ()
        ctx.get_config.return_value = ["ok", 3, None, " "]
        assert P._setting_models(ctx) == ("ok",)
