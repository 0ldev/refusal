"""Local addition (W149, 2026-12-16): send a refused turn straight to one fixed model.

When ``direct_fallback_model`` + ``direct_fallback_base_url`` are set, a detected refusal is not
handed to Hermes's ``fallback_providers`` chain. The same request (messages + tools) is re-sent to
that OpenAI-compatible endpoint and its response replaces the refusal, so the agent loop continues
with tools in the same turn. Later calls in that turn go straight to the same endpoint. If the
direct call fails, the caller falls back to the original behavior (mark content_filter).

Only for primaries whose ``api_mode`` is ``chat_completions`` (the request is already OpenAI chat
format). The endpoint's own reasoning default is kept: no reasoning parameters are sent.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any

logger = logging.getLogger(__name__)

_cfg: dict[str, Any] = {"model": "", "base_url": "", "key_env": "", "timeout": 600.0}
_turns: dict[str, str] = {}  # session_id -> turn_id routed direct
_lock = threading.Lock()
_client = None
_MSG_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")
_PASS_KEYS = ("tools", "tool_choice", "max_tokens", "max_completion_tokens", "parallel_tool_calls")


def configure(ctx: Any) -> None:
    global _client
    def get(key: str, default: Any) -> Any:
        try:
            return ctx.get_config(key, default)
        except Exception:
            return default
    _cfg["model"] = str(get("direct_fallback_model", "") or "").strip()
    _cfg["base_url"] = str(get("direct_fallback_base_url", "") or "").strip()
    _cfg["key_env"] = str(get("direct_fallback_key_env", "") or "").strip()
    try:
        _cfg["timeout"] = float(get("direct_fallback_timeout", 600) or 600)
    except (TypeError, ValueError):
        _cfg["timeout"] = 600.0
    _client = None
    if enabled():
        logger.info("refusal direct fallback -> %s @ %s", _cfg["model"], _cfg["base_url"])


def enabled() -> bool:
    return bool(_cfg["model"] and _cfg["base_url"])


def applies(kwargs: Any) -> bool:
    return enabled() and str(kwargs.get("api_mode") or "chat_completions") == "chat_completions"


def served_by_target(kwargs: Any) -> bool:
    """True when the refused call already went to the direct-fallback model (retrying it is pointless)."""
    model = str(kwargs.get("model") or "").strip().lower()
    base = str(kwargs.get("base_url") or "").strip().rstrip("/").lower()
    return model == _cfg["model"].lower() or (bool(base) and base == _cfg["base_url"].rstrip("/").lower())


def mark_turn(session_id: str, turn_id: str) -> None:
    if session_id and turn_id:
        with _lock:
            _turns.pop(session_id, None)
            _turns[session_id] = turn_id
            while len(_turns) > 1024:
                _turns.pop(next(iter(_turns)))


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


def _build(request: dict) -> dict:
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
    body = {"model": _cfg["model"], "messages": msgs, "stream": False}
    for k in _PASS_KEYS:
        if request.get(k) is not None:
            body[k] = request[k]
    return body


def call(request: Any, session_id: str, why: str) -> Any:
    """Re-send ``request`` to the direct-fallback endpoint; returns a ChatCompletion or raises."""
    global _client
    if not isinstance(request, dict):
        raise TypeError("request is not a dict")
    if _client is None:
        from openai import OpenAI
        key = os.environ.get(_cfg["key_env"], "") if _cfg["key_env"] else ""
        _client = OpenAI(base_url=_cfg["base_url"], api_key=key or "none", timeout=_cfg["timeout"], max_retries=0)
    body = _build(request)
    logger.warning("refusal direct fallback: %s -> model=%s (session=%s, messages=%d, tools=%d)",
                   why, _cfg["model"], session_id, len(body["messages"]), len(body.get("tools") or []))
    resp = _client.chat.completions.create(**body)
    choice = resp.choices[0] if resp.choices else None
    logger.info("refusal direct fallback answered: model=%s finish=%s tool_calls=%d",
                getattr(resp, "model", ""), getattr(choice, "finish_reason", None),
                len(getattr(getattr(choice, "message", None), "tool_calls", None) or []))
    return resp
