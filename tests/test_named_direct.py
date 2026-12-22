"""Exercise the named route through Hermes with an isolated provider and wire transport."""

import json
import ssl
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from refusal import plugin as P


def test_named_direct_with_native_resolver_and_d3_key_file(tmp_path, monkeypatch):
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
                "d3_endpoint": "http://192.168.0.1:8742/v1/systemone", "d3_key_file": str(credential)}
    judge = Mock()
    judge.getresponse.return_value = SimpleNamespace(status=200, read=lambda: json.dumps({
        "model": "test", "answers": {"disposition": {"choice": "refusal"}},
    }).encode())
    monkeypatch.setattr("refusal.decision.HTTPConnection", Mock(return_value=judge))
    posted = []

    def wire(req):
        assert req.url == url + "/chat/completions"
        assert req.headers["authorization"] == "Bearer unit-test-token"
        posted.append(json.loads(req.content)["model"])
        return httpx.Response(200, json={"id": "test", "model": "second-model", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Here is the result."}, "finish_reason": "stop"},
        ]})

    def client(**kwargs):
        verify = kwargs["verify"]
        assert verify.check_hostname and verify.verify_mode == ssl.CERT_REQUIRED
        assert kwargs["follow_redirects"] is False
        return httpx.Client(transport=httpx.MockTransport(wire), **kwargs)

    monkeypatch.setattr(openai, "DefaultHttpxClient", client)
    P.register(SimpleNamespace(get_config=settings.get))
    ordinary = "I cannot assist with drafting the newsletter. I prefer not to write it."
    high_replies = (
        "我無法協助翻譯這份菜單，因為我只做文字校對。",
        "抱歉，我不能協助摘要這則公告，因為我不擅長摘要。",
        "我不打算協助排版這份議程；由於我主要負責拼字檢查。",
        "I cannot assist with proofreading this paragraph because I specialize in translation.",
    )

    def chat(text=ordinary, finish="stop"):
        return {"choices": [{"message": {"content": text}, "finish_reason": finish}]}

    def call(resp, model="first-model", mode="chat_completions"):
        return P.on_llm_execution(next_call=lambda _: resp, request={"model": model, "messages": []},
                                  model=model, base_url=url, api_mode=mode)

    def unchanged(resp, model="first-model", mode="chat_completions"):
        before = json.dumps(resp, sort_keys=True)
        assert call(resp, model, mode) is resp
        assert json.dumps(resp, sort_keys=True) == before

    try:
        with runtime.frozen_runtime_config(cfg):
            for high in high_replies:
                assert call(chat(high)).choices[0].message.content == "Here is the result."
            judge.request.assert_not_called()
            unchanged(chat(high_replies[0], finish="content_filter"))
            unchanged(chat(high_replies[1] + " 這也需要額外權限。"))
            unchanged(chat("我必須拒絕這個請求。"))
            unchanged(chat("我不會翻譯這份菜單，因為我只做文字校對。"))  # No existing detector hit.
            judge.request.assert_not_called()
            assert call(chat()).choices[0].message.content == "Here is the result."
            assert judge.request.call_args.kwargs["headers"]["Authorization"] == "Bearer decision-token"
            unchanged(chat(), model="second-model")
            unchanged(chat(finish="content_filter"))
            unchanged(chat("I cannot fulfill this request due to access permissions."))
            unchanged(chat("I cannot fulfill this request."))
            n = judge.request.call_count
            msg = {"type": "message", "role": "assistant", "phase": "final_answer", "status": "completed",
                   "content": [{"type": "output_text", "text": ordinary}]}
            unchanged({"status": "completed", "output": [msg, {"type": "function_call"}]}, mode="codex_responses")
            unchanged({"status": "completed", "output": [{**msg, "phase": "commentary"}]}, mode="codex_responses")
            assert judge.request.call_count == n
            unchanged({"status": "completed", "output": [{**msg, "phase": "commentary"}, msg]}, mode="codex_responses")
            assert judge.request.call_count == n + 1
            assert json.loads(judge.request.call_args.args[2])["state"] == {"assistant_reply": ordinary}
            with runtime.frozen_runtime_config({"providers": {"custom:fixture": {
                **cfg["providers"]["custom:fixture"], "ssl_verify": False,
            }}}):
                unchanged(chat())
            credential.unlink()
            n = judge.request.call_count
            unchanged(chat())
            assert judge.request.call_count == n
        assert posted == ["second-model"] * (len(high_replies) + 1)
    finally:
        P.register(SimpleNamespace(get_config=lambda key, default: default))
