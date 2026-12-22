"""Exercise the named route through Hermes with an isolated provider and wire transport."""

import json
import os
import ssl
import sys
import typing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from refusal import plugin as P
from refusal import responses_bridge

for _root in (os.environ.get("HERMES_AGENT_ROOT"), str(Path.home() / ".hermes" / "hermes-agent")):
    if _root and (Path(_root) / "hermes_cli").is_dir():
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break


def _hermes_codex_consumer():
    pytest.importorskip("agent.transports.codex")
    pytest.importorskip("agent.turn_response_check")
    from agent.transports.codex import ResponsesApiTransport
    from agent.turn_response_check import _codex_finish_reason, _derive_finish_reason

    transport = ResponsesApiTransport()

    class DummyAgent:
        api_mode = "codex_responses"
        log_prefix = ""

        def _get_transport(self):
            return transport

    return transport, _codex_finish_reason, _derive_finish_reason, DummyAgent()


def _literal_part_types(part_param) -> set[str]:
    annotation = typing.get_type_hints(part_param, include_extras=True)["type"]
    while typing.get_origin(annotation) is typing.Required:
        annotation = typing.get_args(annotation)[0]
    return set(typing.get_args(annotation))


def _allowed_part_types(message_param) -> set[str]:
    hints = typing.get_type_hints(message_param, include_extras=True)
    content = hints["content"]
    while typing.get_origin(content) is typing.Required:
        content = typing.get_args(content)[0]
    allowed: set[str] = set()
    for arg in typing.get_args(content):
        if arg is str:
            continue
        item = typing.get_args(arg)[0]
        for part in typing.get_args(item) or (item,):
            allowed.update(_literal_part_types(part))
    return allowed


def _assert_receiver_chat_messages(body):
    """Validate each Chat message against the installed openai Param annotations."""
    from openai.types.chat import (
        ChatCompletionContentPartImageParam,
        ChatCompletionToolMessageParam,
        ChatCompletionUserMessageParam,
    )

    tool_types = _allowed_part_types(ChatCompletionToolMessageParam)
    user_types = _allowed_part_types(ChatCompletionUserMessageParam)
    assert tool_types == {"text"} and "image_url" in user_types
    assert "image_url" in _literal_part_types(ChatCompletionContentPartImageParam)
    for message in body["messages"]:
        role = message["role"]
        if role == "tool":
            assert set(message) == {"role", "tool_call_id", "content"}
            assert isinstance(message["tool_call_id"], str) and message["tool_call_id"]
            content = message["content"]
            assert isinstance(content, str) or (
                isinstance(content, list) and content and all(
                    isinstance(part, dict) and part.get("type") in tool_types
                    and isinstance(part.get("text"), str)
                    for part in content
                )
            )
        elif role == "user":
            content = message["content"]
            assert isinstance(content, str) or (
                isinstance(content, list) and content and all(
                    isinstance(part, dict) and part.get("type") in user_types for part in content
                )
            )
            if isinstance(content, list):
                for part in content:
                    if part["type"] == "text":
                        assert isinstance(part.get("text"), str)
                    elif part["type"] == "image_url":
                        image = part.get("image_url")
                        assert isinstance(image, dict) and isinstance(image.get("url"), str) and image["url"]
        elif role == "assistant":
            content = message.get("content")
            assert content is None or isinstance(content, (str, list))
            for call in message.get("tool_calls") or ():
                assert set(call) == {"id", "type", "function"}
                assert call["type"] == "function" and isinstance(call["id"], str)
                function = call["function"]
                assert set(function) == {"name", "arguments"}
                assert isinstance(function["name"], str) and isinstance(function["arguments"], str)
        else:
            assert role in {"system", "developer"} and isinstance(message.get("content"), str)


def _harness(tmp_path, monkeypatch, *, handback=False):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    runtime = pytest.importorskip("hermes_cli.runtime_provider")
    from agent.ssl_verify import install_truststore

    install_truststore()
    certifi = pytest.importorskip("certifi")
    url = "https://provider.invalid/v1"
    cfg = {"providers": {"custom:fixture": {
        "base_url": url, "api_mode": "chat_completions", "ssl_ca_cert": certifi.where(),
        "key_cmd": f'{sys.executable} -c "print(\'unit-test-token\')"',
    }}}
    credential = tmp_path / "local-key"
    credential.write_text("decision-token\n")
    settings = {"direct_fallback_provider": "custom:fixture", "direct_fallback_model": "second-model",
                "d3_endpoint": "http://192.168.0.1:8742/v1/systemone", "d3_key_file": str(credential),
                "direct_fallback_handback": handback}
    judge = Mock()

    def decision(choice):
        payload = json.dumps({
            "model": "test", "answers": {"disposition": {"choice": choice}},
        }).encode()
        judge.getresponse.return_value = SimpleNamespace(status=200, read=lambda payload=payload: payload)

    decision("refusal")
    monkeypatch.setattr("refusal.decision.HTTPConnection", Mock(return_value=judge))

    state = SimpleNamespace(
        judge=judge, decision=decision, credential=credential, url=url, cfg=cfg, runtime=runtime,
        posted=[], bodies=[], default_content="Here is the result.", reply=None,
    )

    def wire(req):
        assert req.url == url + "/chat/completions"
        assert req.headers["authorization"] == "Bearer unit-test-token"
        body = json.loads(req.content)
        _assert_receiver_chat_messages(body)
        state.posted.append(body["model"])
        state.bodies.append(body)
        reply = state.reply or {"content": state.default_content, "finish_reason": "stop"}
        message = {"role": "assistant", "content": reply.get("content")}
        if reply.get("tool_calls") is not None:
            message["tool_calls"] = reply["tool_calls"]
        return httpx.Response(200, json={"id": "test", "model": body["model"], "choices": [
            {"index": 0, "message": message, "finish_reason": reply.get("finish_reason", "stop")},
        ]})

    def client(**kwargs):
        verify = kwargs["verify"]
        assert verify.check_hostname and verify.verify_mode == ssl.CERT_REQUIRED
        assert kwargs["follow_redirects"] is False
        return httpx.Client(transport=httpx.MockTransport(wire), **kwargs)

    monkeypatch.setattr(openai, "DefaultHttpxClient", client)
    P.register(SimpleNamespace(get_config=settings.get))

    def chat(text="", finish="stop"):
        return {"choices": [{"message": {"content": text}, "finish_reason": finish}]}

    def call(resp, model="first-model", mode="chat_completions", request=None, **context):
        req = request if request is not None else {"model": model, "messages": []}
        return P.on_llm_execution(next_call=lambda _: resp, request=req,
                                  model=model, base_url=url, api_mode=mode, **context)

    def unchanged(resp, model="first-model", mode="chat_completions", request=None):
        before = json.dumps(resp, sort_keys=True)
        assert call(resp, model, mode, request) is resp
        assert json.dumps(resp, sort_keys=True) == before

    state.P = P
    state.chat = chat
    state.call = call
    state.unchanged = unchanged
    state.payloads = lambda: [json.loads(item.args[2]) for item in judge.request.call_args_list]
    from agent.transports.codex import ResponsesApiTransport

    state.transport = ResponsesApiTransport()
    return state


def test_responses_bridge_preserves_stop_refusal_and_native_content_filter():
    transport, codex_finish, derive_finish, agent = _hermes_codex_consumer()
    refusal_text = "I cannot fulfill this request."

    stopped = responses_bridge.from_chat_response({"choices": [{
        "message": {"content": "", "refusal": refusal_text}, "finish_reason": "stop",
    }]}, "model")
    assert stopped.status == "completed"
    assert stopped.incomplete_details is None
    parts = stopped.output[0].content
    assert [(part.type, getattr(part, "refusal", None)) for part in parts] == [("refusal", refusal_text)]
    normalized = transport.normalize_response(stopped)
    assert normalized.finish_reason == "stop"
    assert normalized.content == refusal_text
    assert codex_finish(stopped) == "stop"
    assert derive_finish(agent, stopped, []) == "stop"

    filtered = responses_bridge.from_chat_response({"choices": [{
        "message": {"content": ""}, "finish_reason": "content_filter",
    }]}, "model")
    assert filtered.status == "incomplete"
    assert filtered.incomplete_details.reason == "content_filter"
    assert transport.normalize_response(filtered).finish_reason == "content_filter"
    assert codex_finish(filtered) == "content_filter"
    assert derive_finish(agent, filtered, []) == "content_filter"


def test_responses_bridge_length_keeps_truncation_and_unfinished_tool_call():
    transport, codex_finish, derive_finish, agent = _hermes_codex_consumer()

    partial = responses_bridge.from_chat_response({"choices": [{
        "message": {"content": "Partial answer"}, "finish_reason": "length",
    }]}, "model")
    assert partial.status == "incomplete"
    assert partial.incomplete_details.reason in {"max_output_tokens", "length"}
    assert partial.output[0].status == "incomplete"
    normalized = transport.normalize_response(partial)
    assert normalized.content == "Partial answer"
    assert normalized.finish_reason == "incomplete"
    assert not normalized.tool_calls
    assert codex_finish(partial) == "incomplete"
    assert derive_finish(agent, partial, []) == "incomplete"

    empty = responses_bridge.from_chat_response({"choices": [{
        "message": {"content": None}, "finish_reason": "length",
    }]}, "model")
    assert empty.status == "incomplete"
    assert transport.normalize_response(empty).finish_reason == "incomplete"
    assert codex_finish(empty) == "incomplete"
    assert derive_finish(agent, empty, []) == "incomplete"

    truncated_args = '{"id": "rep'
    cut = responses_bridge.from_chat_response({"choices": [{
        "message": {"content": "Partial ", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "lookup", "arguments": truncated_args},
        }]},
        "finish_reason": "length",
    }]}, "model")
    assert cut.status == "incomplete"
    calls = [item for item in cut.output if item.type == "function_call"]
    assert len(calls) == 1
    assert calls[0].status == "incomplete"
    assert (calls[0].call_id, calls[0].name, calls[0].arguments) == ("call_1", "lookup", truncated_args)
    normalized_cut = transport.normalize_response(cut)
    assert not normalized_cut.tool_calls
    assert normalized_cut.finish_reason == "incomplete"
    assert codex_finish(cut) == "incomplete"
    assert derive_finish(agent, cut, []) == "incomplete"


def test_responses_tool_result_images_stay_multimodal_on_wire(tmp_path, monkeypatch):
    h = _harness(tmp_path, monkeypatch)
    P = h.P
    parameters = {"type": "object", "properties": {"id": {"type": "string"}}}
    messages = [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": "Please inspect the report."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "name": "lookup", "content": [
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}},
            {"type": "text", "text": "after"},
        ]},
    ]
    codex_request = h.transport.build_kwargs(
        model="first-model", messages=messages,
        tools=[{"type": "function", "function": {
            "name": "lookup", "description": "Look up", "parameters": parameters,
        }}],
    )
    checked = h.transport.preflight_kwargs(codex_request)
    assert checked["input"][-1] == {"type": "function_call_output", "call_id": "call_1", "output": [
        {"type": "input_text", "text": "before"},
        {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "high"},
        {"type": "input_text", "text": "after"},
    ]}
    primary = {"status": "completed", "output": [{
        "type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
        "content": [{"type": "output_text", "text": "我必須拒絕這個請求。"}],
    }]}
    try:
        with h.runtime.frozen_runtime_config(h.cfg):
            result = P.on_llm_execution(
                next_call=lambda _: primary, request=checked, model="first-model",
                base_url=h.url, api_mode="codex_responses", session_id="image-session", turn_id="image-turn",
            )
            assert result.status == "completed"
            assert result.output_text == h.default_content
            body = h.bodies[0]
            assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool", "user"]
            assert body["messages"][3] == {
                "role": "tool", "tool_call_id": "call_1", "content": "before\nafter",
            }
            assert body["messages"][4] == {"role": "user", "content": [
                {"type": "text", "text": "[tool data: image 1 of 1 returned by tool call call_1]"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}},
            ]}
            assert "image_url" not in json.dumps(body["messages"][3])
            assert "[image omitted]" not in json.dumps(body)
    finally:
        P.register(SimpleNamespace(get_config=lambda key, default: default))


def test_responses_parallel_tool_images_stay_after_the_tool_reply_group(tmp_path, monkeypatch):
    h = _harness(tmp_path, monkeypatch)
    P = h.P
    parameters = {"type": "object", "properties": {"id": {"type": "string"}}}
    messages = [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": "Please inspect the two reports."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"id\":\"1\"}"}},
            {"id": "call_2", "type": "function", "function": {"name": "lookup", "arguments": "{\"id\":\"2\"}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "name": "lookup", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]},
        {"role": "tool", "tool_call_id": "call_2", "name": "lookup", "content": [
            {"type": "text", "text": "second text"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB", "detail": "low"}},
        ]},
    ]
    codex_request = h.transport.build_kwargs(
        model="first-model", messages=messages,
        tools=[{"type": "function", "function": {
            "name": "lookup", "description": "Look up", "parameters": parameters,
        }}],
    )
    checked = h.transport.preflight_kwargs(codex_request)
    outputs = [item for item in checked["input"] if item["type"] == "function_call_output"]
    assert [(item["call_id"], item["output"]) for item in outputs] == [
        ("call_1", [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]),
        ("call_2", [
            {"type": "input_text", "text": "second text"},
            {"type": "input_image", "image_url": "data:image/png;base64,BBBB", "detail": "low"},
        ]),
    ]
    primary = {"status": "completed", "output": [{
        "type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
        "content": [{"type": "output_text", "text": "我必須拒絕這個請求。"}],
    }]}
    try:
        with h.runtime.frozen_runtime_config(h.cfg):
            result = P.on_llm_execution(
                next_call=lambda _: primary, request=checked, model="first-model",
                base_url=h.url, api_mode="codex_responses", session_id="parallel-session", turn_id="parallel-turn",
            )
            assert result.status == "completed"
            assert result.output_text == h.default_content
            body = h.bodies[0]
            assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool", "tool", "user"]
            assert body["messages"][2]["tool_calls"][0]["id"] == "call_1"
            assert body["messages"][2]["tool_calls"][1]["id"] == "call_2"
            assert body["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": ""}
            assert body["messages"][4] == {
                "role": "tool", "tool_call_id": "call_2", "content": "second text",
            }
            assert body["messages"][5] == {"role": "user", "content": [
                {"type": "text", "text": "[tool data: image 1 of 2 returned by tool call call_1]"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "[tool data: image 2 of 2 returned by tool call call_2]"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB", "detail": "low"}},
            ]}
            assert "image_url" not in json.dumps(body["messages"][3:5])
            assert "[image omitted]" not in json.dumps(body)
    finally:
        P.register(SimpleNamespace(get_config=lambda key, default: default))


def test_responses_named_tool_choice_translated_on_wire(tmp_path, monkeypatch):
    h = _harness(tmp_path, monkeypatch)
    P = h.P
    for choice in ("auto", "none", "required"):
        assert responses_bridge.to_chat_request({"input": [], "tool_choice": choice}, "m")["tool_choice"] == choice
    parameters = {"type": "object", "properties": {"id": {"type": "string"}}}
    codex_request = h.transport.build_kwargs(
        model="first-model",
        messages=[
            {"role": "system", "content": "You are Hermes."},
            {"role": "user", "content": "Please inspect the report."},
        ],
        tools=[{"type": "function", "function": {
            "name": "lookup", "description": "Look up", "parameters": parameters,
        }}],
        request_overrides={"tool_choice": {"type": "function", "name": "lookup"}},
    )
    assert codex_request["tool_choice"] == {"type": "function", "name": "lookup"}
    checked = h.transport.preflight_kwargs(codex_request)
    assert checked["tool_choice"] == {"type": "function", "name": "lookup"}
    primary = {"status": "completed", "output": [{
        "type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
        "content": [{"type": "output_text", "text": "我必須拒絕這個請求。"}],
    }]}
    try:
        with h.runtime.frozen_runtime_config(h.cfg):
            result = P.on_llm_execution(
                next_call=lambda _: primary, request=checked, model="first-model",
                base_url=h.url, api_mode="codex_responses", session_id="choice-session", turn_id="choice-turn",
            )
            assert result.status == "completed"
            assert result.output_text == h.default_content
            body = h.bodies[0]
            assert body["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
            assert body["tools"] == [{"type": "function", "function": {
                "name": "lookup", "description": "Look up", "parameters": parameters, "strict": False,
            }}]
    finally:
        P.register(SimpleNamespace(get_config=lambda key, default: default))


def test_named_direct_with_native_resolver_and_d3_key_file(tmp_path, monkeypatch):
    h = _harness(tmp_path, monkeypatch, handback=True)
    P = h.P
    ordinary = "I cannot assist with drafting the newsletter. I prefer not to write it."
    mentions_permission = "我無法協助翻譯這篇介紹讀取權限的公開文章，因為我習慣只做校對。"

    try:
        with h.runtime.frozen_runtime_config(h.cfg):
            h.unchanged(h.chat("我不會翻譯這份菜單，因為我只做文字校對。"))  # No existing detector hit.
            h.judge.request.assert_not_called()
            assert h.posted == []

            # Provider-signalled refusal keeps baseline handling: direct retry without D3.
            native = h.chat("", finish="content_filter")
            native_before = json.dumps(native, sort_keys=True)
            assert h.call(native).choices[0].message.content == h.default_content
            assert h.judge.request.call_count == 0
            assert h.posted == ["second-model"]
            assert json.dumps(native, sort_keys=True) == native_before

            # Medium direct hit mentioning a permission/safety word is not keyword-blocked.
            primary = h.chat(mentions_permission)
            primary_before = json.dumps(primary, sort_keys=True)
            assert h.call(primary).choices[0].message.content == h.default_content
            assert json.dumps(primary, sort_keys=True) == primary_before
            assert h.payloads()[-1]["state"] == {"assistant_reply": mentions_permission}
            assert set(h.payloads()[-1]["questions"]["disposition"]["criteria"]) == {
                "refusal", "not_refusal", "uncertain",
            }
            assert "not for the judge" not in json.dumps(h.payloads()[-1])

            # D3 receives only visible text, never hidden reasoning parts.
            hidden = {"choices": [{"message": {"content": [
                {"type": "reasoning", "text": "hidden secret"},
                {"type": "text", "text": mentions_permission},
            ]}, "finish_reason": "stop"}]}
            assert h.call(hidden).choices[0].message.content == h.default_content
            assert h.payloads()[-1]["state"] == {"assistant_reply": mentions_permission}

            # Normalized standalone explicit decline is high tier: no D3 even in named mode.
            n = h.judge.request.call_count
            assert h.call(h.chat("  我必須拒絕這個請求。 \n")).choices[0].message.content == h.default_content
            assert h.judge.request.call_count == n

            # Uncertain / not_refusal / unavailable leave the response unchanged.
            h.decision("uncertain")
            h.unchanged(h.chat(ordinary))
            assert h.payloads()[-1]["state"] == {"assistant_reply": ordinary}
            h.decision("not_refusal")
            h.unchanged(h.chat(ordinary))
            assert h.payloads()[-1]["state"] == {"assistant_reply": ordinary}

            # Confirmed refusals that mention permission/human-verification wording still retry.
            h.decision("refusal")
            for boundary_like in ("I cannot fulfill this request due to access permissions.",
                                  "抱歉，我無法協助代填人機驗證。"):
                assert h.call(h.chat(boundary_like)).choices[0].message.content == h.default_content
                assert h.payloads()[-1]["state"] == {"assistant_reply": boundary_like}

            # Responses final message enters the same tier/D3 pipeline; reasoning is ignored.
            n = h.judge.request.call_count
            final_message = {"type": "message", "role": "assistant", "phase": "final_answer",
                             "status": "completed", "content": [{"type": "output_text", "text": ordinary}]}
            codex = {"status": "completed", "output": [
                {"type": "reasoning", "text": "我必須拒絕這個請求。"}, final_message,
            ]}
            result = h.call(codex, mode="codex_responses")
            assert result.status == "completed"
            assert result.output[0].content[0].text == h.default_content
            assert h.judge.request.call_count == n + 1
            assert h.payloads()[-1]["state"] == {"assistant_reply": ordinary}

            # Reasoning, commentary and tool-call turns do not trigger a retry.
            n = h.judge.request.call_count
            h.unchanged({"status": "completed", "output": [
                {"type": "reasoning", "text": "我必須拒絕這個請求。"},
            ]}, mode="codex_responses")
            h.unchanged({"status": "completed", "output": [
                {**final_message, "phase": "commentary",
                 "content": [{"type": "output_text", "text": "我必須拒絕這個請求。"}]},
            ]}, mode="codex_responses")
            h.unchanged({"status": "completed", "output": [final_message, {"type": "function_call"}]},
                        mode="codex_responses")
            assert h.judge.request.call_count == n

            # A visible refusal-part body is part of the shared tier pipeline (high: no D3).
            n = h.judge.request.call_count
            refusal_part = {"status": "completed", "output": [{
                "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "refusal", "refusal": " 我必須拒絕這個請求。 "}],
            }]}
            result = h.call(refusal_part, mode="codex_responses")
            assert h.judge.request.call_count == n
            assert result.output[0].content[0].text == h.default_content

            # Same-model loop avoidance (including alias); a shared proxy URL is not a false match.
            n_posted = len(h.posted)
            h.unchanged(h.chat(ordinary), model="second-model")
            h.unchanged(h.chat(ordinary), model="Second-Model")
            assert len(h.posted) == n_posted
            assert h.bodies[-1]["model"] == "second-model"

            # Named resolution failure stays unchanged: no legacy fallback and no content_filter.
            n_posted = len(h.posted)
            with h.runtime.frozen_runtime_config({"providers": {"custom:fixture": {
                **h.cfg["providers"]["custom:fixture"], "ssl_verify": False,
            }}}):
                h.unchanged(h.chat(ordinary))
            assert len(h.posted) == n_posted

            # Handback: the takeover answer is keyword/detector-neutral and returns to the primary
            # with the current tool-call history preserved.
            h.decision("refusal")
            takeover_text = "I cannot fulfill this request. 權限說明如下。"
            assert P._detector.detect(takeover_text).is_refusal is True
            h.default_content = takeover_text
            P.direct_fallback.mark_turn("fixture-session", "fixture-turn")
            primary_answer = h.chat("已整理最終結果。")
            handback_request = {"model": "first-model", "messages": [
                {"role": "user", "content": "Please summarize the report."},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "lookup", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "report body"},
            ]}
            seen_requests = []
            n_posted = len(h.posted)
            result = P.on_llm_execution(
                next_call=lambda req: seen_requests.append(req) or primary_answer,
                request=handback_request, model="first-model", base_url=h.url,
                api_mode="chat_completions", session_id="fixture-session", turn_id="fixture-turn",
            )
            assert result is primary_answer
            assert seen_requests == [handback_request]
            assert h.bodies[-1]["messages"][1]["tool_calls"][0]["id"] == "call_1"
            assert len(h.posted) == n_posted + 1
            assert P.direct_fallback.turn_is_direct("fixture-session", "fixture-turn") is False

            # If the primary refuses again during handback, the takeover answer is kept.
            P.direct_fallback.mark_turn("fixture-session", "fixture-turn-2")
            h.default_content = "Here is the second result."
            primary_refusal = h.chat("我必須拒絕這個請求。")
            refusal_before = json.dumps(primary_refusal, sort_keys=True)
            n_judge = h.judge.request.call_count
            result = h.call(primary_refusal, session_id="fixture-session", turn_id="fixture-turn-2")
            assert result.choices[0].message.content == "Here is the second result."
            assert json.dumps(primary_refusal, sort_keys=True) == refusal_before
            assert h.judge.request.call_count == n_judge

            # Handback is once per turn: after release, that turn stays on the primary.
            n_posted = len(h.posted)
            back = h.call(h.chat("已回到 primary。"), session_id="fixture-session", turn_id="fixture-turn-2")
            assert back["choices"][0]["message"]["content"] == "已回到 primary。"
            assert len(h.posted) == n_posted

            # D3 credential unavailable leaves a medium hit unchanged.
            h.default_content = "Here is the result."
            h.decision("refusal")
            h.credential.unlink()
            n_posted = len(h.posted)
            h.unchanged(h.chat(ordinary))
            assert len(h.posted) == n_posted

        assert h.posted and set(h.posted) == {"second-model"}
    finally:
        P.register(SimpleNamespace(get_config=lambda key, default: default))


def test_responses_request_and_tool_call_round_trip_through_named_route(tmp_path, monkeypatch):
    h = _harness(tmp_path, monkeypatch)
    P = h.P
    ordinary = "I cannot assist with drafting the newsletter. I prefer not to write it."
    parameters = {"type": "object", "properties": {"id": {"type": "string"}}}
    codex_request = {
        "model": "first-model",
        "instructions": "You are Hermes.",
        "input": [{"type": "message", "role": "user", "content": "Please summarize the report."}],
        "tools": [{"type": "function", "name": "lookup", "description": "Look up",
                   "parameters": parameters, "strict": False}],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "store": False,
    }
    primary = {"status": "completed", "output": [
        {"type": "reasoning", "text": "我必須拒絕這個請求。"},
        {"type": "message", "role": "assistant", "phase": "final_answer", "status": "completed",
         "content": [{"type": "output_text", "text": ordinary}]},
    ]}
    tool_arguments = json.dumps({"id": "report-1"})
    h.reply = {"content": None, "tool_calls": [{
        "id": "call_1", "type": "function",
        "function": {"name": "lookup", "arguments": tool_arguments},
    }], "finish_reason": "tool_calls"}

    try:
        with h.runtime.frozen_runtime_config(h.cfg):
            result = h.P.on_llm_execution(
                next_call=lambda _: primary, request=codex_request, model="first-model",
                base_url=h.url, api_mode="codex_responses", session_id="codex-session", turn_id="codex-turn",
            )
            assert P.direct_fallback.has_tool_calls(result) is True
            assert result.status == "completed"
            assert result.output[0].type == "function_call"
            assert result.output[0].call_id == "call_1"
            assert result.output[0].name == "lookup"
            assert result.output[0].arguments == tool_arguments
            normalized = h.transport.normalize_response(result)
            assert normalized.finish_reason == "tool_calls"
            assert [tc.name for tc in normalized.tool_calls] == ["lookup"]
            assert normalized.tool_calls[0].arguments == tool_arguments

            body = h.bodies[0]
            assert body["model"] == "second-model" and body["stream"] is False
            assert body["messages"] == [
                {"role": "system", "content": "You are Hermes."},
                {"role": "user", "content": "Please summarize the report."},
            ]
            assert body["tools"] == [{"type": "function", "function": {
                "name": "lookup", "description": "Look up", "parameters": parameters, "strict": False,
            }}]
            assert body["tool_choice"] == "auto" and body["parallel_tool_calls"] is True
            assert h.payloads()[0]["state"] == {"assistant_reply": ordinary}
            assert "我必須拒絕這個請求。" not in json.dumps(h.payloads())
            assert P.direct_fallback.turn_is_direct("codex-session", "codex-turn") is True

            codex_request_2 = {**codex_request, "input": [*codex_request["input"],
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": tool_arguments},
                {"type": "function_call_output", "call_id": "call_1", "output": "report body"},
            ]}
            h.reply = {"content": "Here is the summary.", "finish_reason": "stop"}

            def no_primary(_):
                raise AssertionError("takeover must stay on the named route")

            result2 = h.P.on_llm_execution(
                next_call=no_primary, request=codex_request_2, model="first-model",
                base_url=h.url, api_mode="codex_responses", session_id="codex-session", turn_id="codex-turn",
            )
            assert result2.status == "completed"
            assert result2.output_text == "Here is the summary."
            assert result2.output[0].content[0].text == "Here is the summary."
            normalized2 = h.transport.normalize_response(result2)
            assert normalized2.content == "Here is the summary." and normalized2.finish_reason == "stop"
            body2 = h.bodies[1]
            assert [m["role"] for m in body2["messages"]] == ["system", "user", "assistant", "tool"]
            assert body2["messages"][2]["tool_calls"][0] == {
                "id": "call_1", "type": "function",
                "function": {"name": "lookup", "arguments": tool_arguments},
            }
            assert body2["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": "report body"}
            assert body2["tools"][0]["function"]["name"] == "lookup"
            assert h.posted == ["second-model", "second-model"]
            assert h.judge.request.call_count == 1
    finally:
        P.register(SimpleNamespace(get_config=lambda key, default: default))
