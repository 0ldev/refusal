"""Local addition (W149, 2026-12-16): send a refused turn straight to one fixed model.

When ``direct_fallback_model`` and a named provider (``direct_fallback_provider``, with
``direct_fallback_base_url``/``direct_fallback_key_env`` as the legacy route) are set, a detected
refusal is not handed to Hermes's ``fallback_providers`` chain. The same request is re-sent to
that Chat Completions endpoint and its response replaces the refusal, so the agent loop continues
with tools in the same turn. Later calls in that turn go straight to the same route. If the
direct call fails, the caller falls back to the original behavior.

Primaries in ``chat_completions`` and ``codex_responses`` are supported: a Responses request is
translated to chat messages/tools and the reply is returned as a Responses-shaped object. The
endpoint's own reasoning default is kept: no reasoning parameters are sent.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import responses_bridge

logger = logging.getLogger(__name__)

_cfg: dict[str, Any] = {"model": "", "provider": "", "base_url": "", "key_env": "", "timeout": 600.0, "handback": False, "enabled": True}
_turns: dict[str, str] = {}  # session_id -> turn_id routed direct
_handed_back: dict[str, str] = {}  # session_id -> turn_id already handed back once
_lock = threading.Lock()
_client = None
_MSG_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")
_PASS_KEYS = ("tools", "tool_choice", "max_tokens", "max_completion_tokens", "parallel_tool_calls")


_ctx: Any = None
_loaded_at = 0.0
_REFRESH_SECONDS = 5.0


def _flag(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip():
        return value.strip().lower() in ("1", "true", "yes", "on")
    return default


def _load() -> None:
    """(Re)read the settings; called at register and at most every few seconds afterwards, so
    `hermes config set plugins.entries.refusal.settings.direct_fallback_*` takes effect without a reload."""
    global _client, _loaded_at
    ctx = _ctx
    def get(key: str, default: Any) -> Any:
        try:
            return ctx.get_config(key, default)
        except Exception:
            return default
    before = (_cfg["model"], _cfg["base_url"], _cfg["key_env"], _cfg["timeout"])
    _cfg["enabled"] = _flag(get("direct_fallback_enabled", True), True)
    _cfg["handback"] = _flag(get("direct_fallback_handback", False), False)
    for name in ("model", "provider", "base_url", "key_env"):
        value = get(f"direct_fallback_{name}", "")
        _cfg[name] = value.strip() if isinstance(value, str) else ""
    try:
        _cfg["timeout"] = float(get("direct_fallback_timeout", 600) or 600)
    except (TypeError, ValueError):
        _cfg["timeout"] = 600.0
    if before != (_cfg["model"], _cfg["base_url"], _cfg["key_env"], _cfg["timeout"]):
        _client = None
    _loaded_at = time.monotonic()


def configure(ctx: Any) -> None:
    global _ctx
    _ctx = ctx
    _load()
    if _cfg["model"] and (_cfg["provider"] or _cfg["base_url"]):
        logger.info("refusal direct fallback configured (named=%s, enabled=%s, handback=%s)",
                    bool(_cfg["provider"]), _cfg["enabled"], _cfg["handback"])


def _fresh() -> None:
    if _ctx is not None and time.monotonic() - _loaded_at >= _REFRESH_SECONDS:
        _load()


def enabled() -> bool:
    _fresh()
    return bool(_cfg["enabled"] and _cfg["model"] and (_cfg["provider"] or _cfg["base_url"]))


def uses_named_provider() -> bool:
    _fresh()
    return bool(_cfg["provider"])


def _api_mode(kwargs: Any) -> str:
    mode = str(kwargs.get("api_mode") or "")
    if mode:
        return mode
    request = kwargs.get("request")
    if isinstance(request, dict) and "input" in request and "messages" not in request:
        return "codex_responses"
    return "chat_completions"


def uses_responses(request: Any, context: Any) -> bool:
    mode = str(context.get("api_mode") or "")
    if mode:
        return mode == "codex_responses"
    return isinstance(request, dict) and "input" in request and "messages" not in request


def applies(kwargs: Any) -> bool:
    return enabled() and _api_mode(kwargs) in ("chat_completions", "codex_responses")


def _same_target(context: Any, request: dict, model: str) -> bool:
    # Keep the existing same-model exclusion, even across endpoint aliases.
    # A shared proxy URL alone says nothing about which model handled the call.
    models = {str(value or "").strip().casefold() for value in (context.get("model"), request.get("model"))}
    return model.casefold() in models


def _named_client(provider: str, model: str, timeout: float) -> Any:
    from agent.ssl_verify import resolve_httpx_verify
    from hermes_cli.config import get_custom_provider_tls_settings
    from hermes_cli.route_identity import normalize_route_base_url
    from hermes_cli.runtime_provider import frozen_runtime_config, load_config, resolve_runtime_provider
    from hermes_cli.runtime_provider_custom import named_custom_provider_config_path
    from openai import DefaultHttpxClient, OpenAI

    config = load_config()
    path = named_custom_provider_config_path(provider, config) if provider.startswith("custom:") else None
    if not path:
        raise ValueError("named direct fallback provider not configured")
    entry = config[path[0]][path[1]]
    base_url = str(entry.get("api") or entry.get("url") or entry.get("base_url") or "").strip()
    parsed = urlsplit(base_url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
        raise ValueError("named direct fallback needs a verified HTTPS endpoint")

    # Look up TLS on the exact named entry, not whichever provider shares its URL.
    tls = get_custom_provider_tls_settings(base_url, custom_providers=[{**entry, "base_url": base_url}])
    ca = tls.get("ssl_ca_cert")
    if tls.get("ssl_verify") is False or (ca and not Path(ca).expanduser().is_file()):
        raise ValueError("named direct fallback has invalid TLS settings")
    verify = resolve_httpx_verify(ca_bundle=ca, ssl_verify=tls.get("ssl_verify"), base_url=base_url)
    if verify is False:
        raise ValueError("named direct fallback requires TLS verification")
    with frozen_runtime_config(config):
        runtime = resolve_runtime_provider(requested=provider, target_model=model)
    if (runtime.get("provider") != "custom" or runtime.get("api_mode") != "chat_completions"
            or normalize_route_base_url(runtime.get("base_url")) != normalize_route_base_url(base_url)
            or not runtime.get("api_key")):
        raise ValueError("named direct fallback did not resolve to the configured Chat Completions route")
    return OpenAI(base_url=runtime["base_url"], api_key=runtime["api_key"], timeout=timeout,
                  default_headers=runtime.get("extra_headers"), max_retries=0,
                  http_client=DefaultHttpxClient(verify=verify, follow_redirects=False))


def mark_turn(session_id: str, turn_id: str) -> None:
    if session_id and turn_id:
        with _lock:
            _turns.pop(session_id, None)
            _turns[session_id] = turn_id
            while len(_turns) > 1024:
                _turns.pop(next(iter(_turns)))


def has_tool_calls(resp: Any) -> bool:
    choices = resp.get("choices") if isinstance(resp, dict) else getattr(resp, "choices", None)
    if choices:
        choice = choices[0]
        message = choice.get("message") if isinstance(choice, dict) else getattr(choice, "message", None)
        if isinstance(message, dict):
            return bool(message.get("tool_calls"))
        return bool(getattr(message, "tool_calls", None))
    output = resp.get("output") if isinstance(resp, dict) else getattr(resp, "output", None)
    if isinstance(output, (list, tuple)):
        return any(
            (item.get("type") if isinstance(item, dict) else getattr(item, "type", None))
            in ("function_call", "custom_tool_call")
            for item in output
        )
    return False


def should_hand_back(resp: Any, session_id: str, turn_id: str) -> bool:
    """Hand back when the takeover model is done (no tool calls) and this turn hasn't been handed back yet."""
    _fresh()
    if not _cfg["handback"] or has_tool_calls(resp):
        return False
    with _lock:
        return _handed_back.get(session_id) != turn_id


def release_turn(session_id: str, turn_id: str) -> None:
    with _lock:
        _turns.pop(session_id, None)
        _handed_back.pop(session_id, None)
        _handed_back[session_id] = turn_id
        while len(_handed_back) > 1024:
            _handed_back.pop(next(iter(_handed_back)))


def turn_is_direct(session_id: str, turn_id: str) -> bool:
    with _lock:
        return bool(session_id and turn_id and _turns.get(session_id) == turn_id)


def _sanitize_content(content: Any) -> Any:
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                part = {k: v for k, v in part.items() if k != "cache_control"}
            out.append(part)
        return out
    return content


def _build(request: dict, model: str) -> dict:
    msgs = []
    for m in request.get("messages") or []:
        if not isinstance(m, dict):
            continue
        mm = {k: m[k] for k in _MSG_KEYS if k in m and m[k] is not None}
        if "content" in mm:
            mm["content"] = _sanitize_content(mm["content"])
        elif mm.get("role") == "assistant":
            mm["content"] = ""
        msgs.append(mm)
    body = {"model": model, "messages": msgs, "stream": False}
    for k in _PASS_KEYS:
        if request.get(k) is not None:
            body[k] = request[k]
    return body


def call(request: Any, session_id: str, why: str, context: Any) -> Any:
    """Re-send to the configured route, or return None when already served by the target."""
    global _client
    if not isinstance(request, dict):
        raise TypeError("request is not a dict")
    model, provider, base_url, timeout = (_cfg[k] for k in ("model", "provider", "base_url", "timeout"))
    if _same_target(context, request, model):
        return None
    responses = uses_responses(request, context)
    if provider:
        client = _named_client(provider, model, timeout)
    else:
        from openai import OpenAI
        if _client is None:
            key = os.environ.get(_cfg["key_env"], "") if _cfg["key_env"] else ""
            _client = OpenAI(base_url=base_url, api_key=key or "none", timeout=timeout, max_retries=0)
        client = _client
    if client is None:
        return None
    body = _build(responses_bridge.to_chat_request(request, model), model) if responses else _build(request, model)
    logger.warning("refusal direct fallback: %s -> model=%s (session=%s, messages=%d, tools=%d)",
                   why, model, session_id, len(body["messages"]), len(body.get("tools") or []))
    try:
        resp = client.chat.completions.create(**body)
    finally:
        if provider:
            client.close()
    choice = resp.choices[0] if resp.choices else None
    logger.info("refusal direct fallback answered: model=%s finish=%s tool_calls=%d",
                getattr(resp, "model", ""), getattr(choice, "finish_reason", None),
                len(getattr(getattr(choice, "message", None), "tool_calls", None) or []))
    return responses_bridge.from_chat_response(resp, model) if responses else resp
