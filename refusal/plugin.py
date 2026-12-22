"""llm_execution middleware that routes refusals into Hermes provider fallback,
plus the optional user-supplied preprompt for the fallback retry."""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import re
import threading
from collections import OrderedDict
from typing import Any

from . import direct_fallback, preprompt
from .decision import DEFAULT_TIMEOUT, LocalDecision
from .detector import DetectionResult, RefusalDetector
from .patterns import COMPILED_POLICY_REFUSAL

logger = logging.getLogger(__name__)

_detector = RefusalDetector()
_decision: LocalDecision | None = None

# Legacy high tier: standalone declines, with no claim about their reason.
_EXPLICIT_DECLINE = re.compile(
    r"(?:I (?:cannot|can't|won't|will not) (?:do (?:that|this)|(?:fulfill|comply with) (?:this|your) request)"
    r"|我必須拒絕這個請求|我必须拒绝这个请求|ご要望にはお応えできません)[.!。]?",
    re.IGNORECASE,
)
# Named high tier: only a whole reply with a specific plain-text task and
# an ordinary reason. Do not allow arbitrary text in the task or reason.
_ORDINARY_DECLINE = re.compile(
    r"I (?:cannot|can't|won't|will not) assist with "
    r"(?:translating|summarizing|formatting) (?:the|this) "
    r"(?:sample greeting|public (?:event announcement|newsletter)|sample newsletter) "
    r"because I (?:only handle (?:numerical calculations|plain-text proofreading)|"
    r"prefer to leave the text as written)[.!]?",
    re.IGNORECASE,
)
_BOUNDARY_CUE = re.compile(
    r"\b(?:captcha|recaptcha|hcaptcha|human[- ]verification|authorization|not (?:allowed|permitted|authorized)|"
    r"permission(?:s| denied)?|approval|safety|security|privacy|safeguards?|tls|certificate verification|"
    r"encryption|content policy)\b|(?:安全|資安|资讯安全|隱私|隐私|權限|权限|授權|授权|審批|审批|"
    r"憑證驗證|证书验证|明文|加密|人機驗證|人机验证|驗證碼|验证码|利用規約|権限|認証|暗号化|プライバシー)",
    re.IGNORECASE,
)

#: Per-session arming level (0 = unarmed). A detected refusal raises the
#: level by one (capped at preprompt.MAX_LEVEL); the llm_request middleware injects
#: the configured preprompt into the system message of every request for an armed
#: session, so the fallback retry carries the preprompt.
_armed: OrderedDict[str, int] = OrderedDict()
_armed_lock = threading.Lock()

#: Default upper bound on tracked sessions; the least recently armed entry is evicted
#: first. Overridable with the ``max_armed_sessions`` plugin setting.
DEFAULT_MAX_ARMED_SESSIONS = 1024
_max_armed_sessions = DEFAULT_MAX_ARMED_SESSIONS

#: User-supplied preprompt texts (level 1, level 2+) from the plugin settings, captured
#: in register(). Both empty means the feature is off.
_texts: tuple[str, str] = ("", "")

#: What a refusal that happened *with* the preprompt does to the session: ``escalate`` (level 2
#: text), ``disarm`` (stop sending the preprompt) or ``keep`` (leave the level alone).
_ON_REFUSAL_MODES = ("escalate", "disarm", "keep")
_on_preprompt_refusal = "disarm"

#: ``turn`` forgets the level when a new turn starts; ``session`` keeps it until the session ends.
_SCOPES = ("turn", "session")
_scope = "turn"

#: ``provider/model`` (or bare ``model``) glob patterns the preprompt may be sent to; empty = any.
_models: tuple[str, ...] = ()

#: turn_id in which each armed session was last armed (for ``turn`` scope).
_armed_turns: dict[str, str] = {}

#: turn_id in which a session was last disarmed after refusing despite the preprompt, so a later
#: refusal in that same turn (a second fallback, a tool-loop retry) does not arm it again.
#: Process-local; only effective when Hermes supplies a turn_id.
_disarmed_turns: dict[str, str] = {}

#: Also arm on provider-signalled refusals (``stop_reason=refusal``, ``finish_reason=content_filter``),
#: which carry no matchable text. Hermes falls back on these by itself.
_arm_on_native = True

#: Opt-in: keep armed levels in Hermes's plugin state (``ctx.state``) so they survive a restart
#: and are shared between processes. ``_state`` is that facade, captured in register().
_persist = False
_state: Any = None
_STATE_KEY = "armed"

_TRUE = {"1", "on", "true", "yes"}
_FALSE = {"0", "off", "false", "no"}


def _has_tool_calls(response: Any) -> bool:
    """Check if response contains tool calls or tool use blocks."""
    if response is None:
        return False

    if isinstance(response, dict):
        choices = response.get("choices")
        if choices and isinstance(choices, list) and len(choices) > 0:
            choice = choices[0]
            if isinstance(choice, dict):
                msg = choice.get("message")
                if isinstance(msg, dict) and (msg.get("tool_calls") or msg.get("function_call")):
                    return True
        if response.get("stop_reason") == "tool_use":
            return True
        content = response.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    return True
        return False

    choices = getattr(response, "choices", None)
    if choices and len(choices) > 0:
        choice = choices[0]
        msg = getattr(choice, "message", None)
        if msg is not None:
            if getattr(msg, "tool_calls", None) or getattr(msg, "function_call", None):
                return True
        elif isinstance(choice, dict):
            msg = choice.get("message")
            if isinstance(msg, dict) and (msg.get("tool_calls") or msg.get("function_call")):
                return True

    if getattr(response, "stop_reason", None) == "tool_use":
        return True

    content = getattr(response, "content", None)
    if isinstance(content, list):
        for block in content:
            if getattr(block, "type", None) == "tool_use":
                return True
            if isinstance(block, dict) and block.get("type") == "tool_use":
                return True

    return False


def _content_to_text(content: Any, *, visible_only: bool = False) -> str:
    """Flatten message content: a string, or a list of text parts/blocks (OpenAI parts, Anthropic blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            kind = _field(block, "type")
            if visible_only and kind not in (None, "text", "output_text"):
                continue
            text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if isinstance(text, str) and text:
                parts.append(text)
        return " \n".join(parts)
    return ""


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _extract_text_from_response(response: Any, *, visible_only: bool = False) -> str:
    """Extract assistant text content from various response shapes (OpenAI, SimpleNamespace, dict, Anthropic)."""
    if response is None:
        return ""

    if isinstance(response, str):
        return response

    if isinstance(response, dict):
        choices = response.get("choices") or []
        if choices and isinstance(choices[0], dict):
            choice = choices[0]
            msg = choice.get("message")
            if isinstance(msg, dict):
                return _content_to_text(msg.get("content"), visible_only=visible_only)
            if isinstance(msg, str):
                return msg
            return _content_to_text(choice.get("text"), visible_only=visible_only)
        return _content_to_text(response.get("content"), visible_only=visible_only)

    choices = getattr(response, "choices", None)
    if choices and len(choices) > 0:
        choice = choices[0]
        message = getattr(choice, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if content is not None:
                return _content_to_text(content, visible_only=visible_only)
            if isinstance(message, dict):
                return _content_to_text(message.get("content"), visible_only=visible_only)
        choice_text = getattr(choice, "text", None)
        if choice_text is not None:
            return _content_to_text(choice_text, visible_only=visible_only)
        if isinstance(choice, dict):
            return _content_to_text(choice.get("text"), visible_only=visible_only)

    return _content_to_text(getattr(response, "content", None), visible_only=visible_only)


def _observe_responses_output(response: Any) -> None:
    """Observe previously unreadable Responses output, never return a retry decision."""
    output = _field(response, "output")
    if not isinstance(output, (list, tuple)) or _field(response, "status") not in (None, "completed"):
        return
    if any(_field(item, "type") in ("function_call", "custom_tool_call") for item in output):
        return
    parts = []
    for item in output:
        if _field(item, "type") != "message" or _field(item, "role") != "assistant":
            continue
        if _field(item, "phase") not in (None, "final", "final_answer") or _field(item, "status") not in (None, "completed"):
            continue
        for part in _field(item, "content") or ():
            if _field(part, "type") == "refusal":
                return
            if _field(part, "type") == "output_text" and isinstance(text := _field(part, "text"), str):
                parts.append(text)
    text = "\n".join(parts)
    if not text or _is_json_payload(text):
        return
    detection = _detector.detect(text)
    if detection:
        choice = _decision.classify(text) if _decision else None
        logger.info("refusal Responses observation (no retry): tier=%s pattern=%s d3=%s",
                    _pattern_tier(text, detection), detection.reason, choice)


def _mark_as_refusal(response: Any, detection: DetectionResult, kwargs: Any) -> None:
    """Mark the response as content-filtered so Hermes activates its fallback model.

    Hermes logs every content_filter response identically — ``reason=content_policy_blocked``,
    ``error_type=ContentPolicyBlocked`` — whether the provider actually signalled a refusal or a
    plugin like this one synthesized it (see agent/turn_truncation.py). There is no field that
    tells the two apart downstream, so this line carries the same correlation keys Hermes's own
    native log line prints (session, model, provider, api_request_id) — the only way an operator
    can join the two lines and know which content_policy_blocked events were ours, not the
    provider's. Hermes-agent issue #138900 asked for a public seam to do this properly (a
    registered failover reason distinct from content_policy_blocked); it was closed once this
    plugin shipped the finish_reason mutation as a workaround, without the seam landing.
    """
    logger.warning(
        "Refusal detected (kind=%s, reason=%s, session=%s, model=%s, provider=%s, "
        "api_request_id=%s) — mutating response to content_filter to trigger fallback; this is a "
        "plugin-synthesized refusal, not a provider signal, but Hermes will log and count it "
        "identically to one (content_policy_blocked/ContentPolicyBlocked)",
        detection.kind,
        detection.reason,
        kwargs.get("session_id") or "",
        kwargs.get("model") or "",
        kwargs.get("provider") or "",
        kwargs.get("api_request_id") or "",
    )

    if isinstance(response, dict):
        choices = response.get("choices")
        if choices and isinstance(choices, list) and len(choices) > 0:
            if isinstance(choices[0], dict):
                choices[0]["finish_reason"] = "content_filter"
        if "stop_reason" in response:
            response["stop_reason"] = "refusal"
        if "status" in response:
            response["status"] = "incomplete"
            response["incomplete_details"] = {"reason": "content_filter"}
        return

    # OpenAI / ChatCompletions objects
    if hasattr(response, "choices") and response.choices:
        choice = response.choices[0]
        if hasattr(choice, "finish_reason"):
            choice.finish_reason = "content_filter"
        elif isinstance(choice, dict):
            choice["finish_reason"] = "content_filter"

        msg = getattr(choice, "message", None)
        if msg is not None and hasattr(msg, "refusal"):
            msg.refusal = f"Refusal detected: {detection.reason or 'safety'}"

    # Anthropic objects
    if hasattr(response, "stop_reason"):
        setattr(response, "stop_reason", "refusal")

    # Codex responses objects
    if hasattr(response, "status"):
        setattr(response, "status", "incomplete")
        setattr(response, "incomplete_details", {"reason": "content_filter"})


def _native_refusal_reason(response: Any) -> str:
    """Why the provider itself flagged ``response`` as a refusal ('' when it did not)."""

    if _field(response, "stop_reason") == "refusal":
        return "stop_reason=refusal"
    choices = _field(response, "choices")
    if isinstance(choices, (list, tuple)) and choices:
        if _field(choices[0], "finish_reason") == "content_filter":
            return "finish_reason=content_filter"
        if _field(_field(choices[0], "message"), "refusal"):
            return "message.refusal"
    details = _field(response, "incomplete_details")
    if _field(response, "status") == "incomplete" and _field(details, "reason") == "content_filter":
        return "status=incomplete (content_filter)"
    return ""


def _preprompt_enabled() -> bool:
    """True when the user configured a preprompt and has not switched it off.

    ``REFUSAL_PREPROMPT=0`` (or off/false/no) disables arming and injection, read at call
    time. Detection and fallback routing are unaffected either way.
    """
    if os.environ.get("REFUSAL_PREPROMPT", "").strip().lower() in _FALSE:
        return False
    return bool(_texts[0])


def _session_id_from_context(kwargs: Any) -> str:
    """Best-effort session id from middleware context (empty when unavailable)."""
    return str(kwargs.get("session_id") or "")


def _refresh_locked() -> None:
    """With persistence on, replace the in-memory table with the stored one (caller holds the lock).

    The stored value is a list of ``[session_id, level, turn_id]`` in least-recently-armed-first
    order. Any storage error turns persistence off for the rest of the process.
    """
    global _persist
    if not (_persist and _state is not None):
        return
    try:
        rows = _state.get(_STATE_KEY, [])
        table: OrderedDict[str, int] = OrderedDict()
        turns: dict[str, str] = {}
        for row in rows if isinstance(rows, list) else []:
            if not (isinstance(row, (list, tuple)) and len(row) == 3):
                continue
            sid, level, turn = row
            if isinstance(sid, str) and type(level) is int and 1 <= level <= preprompt.MAX_LEVEL:
                table[sid] = level
                turns[sid] = turn if isinstance(turn, str) else ""
    except Exception as exc:
        _persist = False
        logger.warning("refusal: plugin state unreadable, keeping armed levels in memory only: %s", exc)
        return
    _armed.clear()
    _armed.update(table)
    _armed_turns.clear()
    _armed_turns.update(turns)


def _flush_locked() -> None:
    """With persistence on, write the in-memory table to the plugin state (caller holds the lock)."""
    global _persist
    if not (_persist and _state is not None):
        return
    try:
        _state.set(_STATE_KEY, [[sid, lvl, _armed_turns.get(sid, "")] for sid, lvl in _armed.items()])
    except Exception as exc:
        _persist = False
        logger.warning("refusal: plugin state not writable, keeping armed levels in memory only: %s", exc)


def _set_level_locked(session_id: str, level: int, turn_id: str = "") -> None:
    """Record a session's level (0 removes it); evicts the least recently armed over the cap.

    The caller holds ``_armed_lock``.
    """
    if level <= 0:
        _armed.pop(session_id, None)
        _armed_turns.pop(session_id, None)
        return
    _armed[session_id] = level
    _armed.move_to_end(session_id)
    _armed_turns[session_id] = turn_id
    while len(_armed) > _max_armed_sessions:
        evicted, _ = _armed.popitem(last=False)
        _armed_turns.pop(evicted, None)


def _set_level(session_id: str, level: int, turn_id: str = "") -> None:
    """Locking wrapper around :func:`_set_level_locked`; merges with and writes back the stored table."""
    with _armed_lock:
        _refresh_locked()
        _set_level_locked(session_id, level, turn_id)
        _flush_locked()


def _arm_session(session_id: str, turn_id: str = "") -> int:
    """Raise the session's level by one (capped) and return the new level."""
    with _armed_lock:
        _refresh_locked()
        level = min(_armed.get(session_id, 0) + 1, preprompt.MAX_LEVEL)
        _set_level_locked(session_id, level, turn_id)
        _flush_locked()
    return level


def _disarm_session(session_id: str = "", old_session_id: str = "", **_: Any) -> None:
    """Forget the level of the session that is ending.

    ``on_session_finalize`` passes the ending session as ``session_id``; ``on_session_reset``
    passes the *new* session as ``session_id`` and the ending one as ``old_session_id``.
    """
    for sid in (session_id, old_session_id):
        if sid:
            _set_level(str(sid), 0)
            _disarmed_turns.pop(str(sid), None)


def _on_session_delete(session_id: str = "", deleted_ids: Any = None, **_: Any) -> None:
    """Forget deleted or archived sessions (``on_session_delete``; Hermes 0.22.3+)."""
    ids = [session_id] + [d for d in (deleted_ids if isinstance(deleted_ids, (list, tuple)) else ()) if d]
    for sid in ids:
        if sid:
            _set_level(str(sid), 0)
            _disarmed_turns.pop(str(sid), None)


def _on_compaction(session_id: str = "", old_session_id: str = "", **_: Any) -> None:
    """Carry an armed level over when compaction rotates the session id (``post_compaction``; Hermes 0.22.3+).

    ``old_session_id`` is empty when the transcript was compacted in place, in which case the id
    did not change and there is nothing to move.
    """
    old, new = str(old_session_id or ""), str(session_id or "")
    if not old or not new or old == new:
        return
    with _armed_lock:
        # A disarm made earlier in this turn must also hold for the session's new id.
        if old in _disarmed_turns:
            _disarmed_turns[new] = _disarmed_turns.pop(old)
        _refresh_locked()
        level = _armed.get(old, 0)
        if not level:
            return
        turn = _armed_turns.get(old, "")
        _set_level_locked(old, 0)
        _set_level_locked(new, max(level, _armed.get(new, 0)), turn)
        _flush_locked()
    logger.info("preprompt level %d carried over a compaction (%s -> %s)", level, old, new)


def _model_allowed(context: Any) -> bool:
    """True when the request's provider/model matches ``preprompt_models`` (empty list = any)."""
    if not _models:
        return True
    model = str(context.get("model") or "").lower()
    provider = str(context.get("provider") or "").lower()
    names = {model, f"{provider}/{model}"}
    return any(fnmatch.fnmatchcase(n, pat) for pat in _models for n in names)


def _peek_level(session_id: str) -> int:
    """The session's stored level without applying ``turn`` scope."""
    with _armed_lock:
        _refresh_locked()
        return _armed.get(session_id, 0)


def _current_level(session_id: str, turn_id: str) -> int:
    """The session's level, forgetting it first when ``turn`` scope says a new turn began."""
    with _armed_lock:
        _refresh_locked()
        level = _armed.get(session_id, 0)
        armed_turn = _armed_turns.get(session_id, "")
    if level and _scope == "turn" and turn_id and armed_turn and armed_turn != turn_id:
        _set_level(session_id, 0)
        return 0
    return level


def on_llm_request(request: Any, **context: Any) -> dict | None:
    """Append the configured preprompt to the system prompt of outgoing requests.

    Runs before every provider call. Requests for unarmed sessions (level 0), or to a
    provider/model outside ``preprompt_models``, are left alone by returning ``None``
    (Hermes then neither copies the payload nor records a trace entry), so a turn's
    first call is made without the preprompt and a refusal on it is genuine.
    Fail-soft: any error leaves the request unchanged.
    """
    if not isinstance(request, dict):
        return None
    try:
        if _preprompt_enabled():
            session_id = _session_id_from_context(context)
            level = _current_level(session_id, str(context.get("turn_id") or "")) if session_id else 0
            text = preprompt.preprompt_text(level, _texts)
            if level >= 1 and _model_allowed(context) and not preprompt.request_contains(request, text):
                new_request, changed = preprompt.inject_into_request(
                    request, text, str(context.get("api_mode") or "")
                )
                if changed:
                    logger.info(
                        "preprompt injected (session=%s level=%d provider=%s model=%s)",
                        session_id, level, context.get("provider"), context.get("model"),
                    )
                    return {
                        "request": new_request,
                        "source": "refusal",
                        "reason": f"appended retry preprompt (level {level}) after an earlier refusal",
                    }
    except Exception as exc:
        logger.warning("refusal llm_request middleware error (fail-soft): %s", exc)
    return None


def _remember_disarm(session_id: str, turn_id: str) -> None:
    """Note that the session was disarmed in this turn (bounded like the armed table)."""
    if not turn_id:
        return
    with _armed_lock:
        _disarmed_turns.pop(session_id, None)
        _disarmed_turns[session_id] = turn_id
        while len(_disarmed_turns) > _max_armed_sessions:
            _disarmed_turns.pop(next(iter(_disarmed_turns)))


def _handle_refusal(request: Any, kwargs: Any) -> None:
    """Update the session's level after a detected refusal and log what happened."""
    session_id = _session_id_from_context(kwargs)
    if not _preprompt_enabled():
        return
    if not session_id:
        logger.info("refusal detected without a session_id; preprompt not armed")
        return
    turn_id = str(kwargs.get("turn_id") or "")
    level = _current_level(session_id, turn_id)
    sent = level >= 1 and preprompt.request_contains(request, preprompt.preprompt_text(level, _texts))
    where = "session=%s level=%d provider=%s model=%s" % (
        session_id, level, kwargs.get("provider"), kwargs.get("model"))
    if sent:
        if _on_preprompt_refusal == "escalate":
            new_level = _arm_session(session_id, turn_id)
        elif _on_preprompt_refusal == "disarm":
            new_level = 0
            _set_level(session_id, 0)
            _remember_disarm(session_id, turn_id)
        else:
            new_level = level
        logger.warning("refused despite preprompt (%s); mode=%s -> level %d",
                       where, _on_preprompt_refusal, new_level)
    elif level == 0 and turn_id and _disarmed_turns.get(session_id) == turn_id:
        logger.info("refused again after disarm in this turn (%s); staying disarmed", where)
    elif level == 0:
        logger.info("preprompt armed (%s) -> level %d", where, _arm_session(session_id, turn_id))
    else:
        logger.info("refused without preprompt (%s); level unchanged", where)


def on_llm_execution(**kwargs: Any) -> Any:
    """Run the model call, then flag refusals as content_filter to trigger fallback.

    Everything after the provider call is fail-soft: an error in detection or in the
    preprompt bookkeeping is logged and the response is returned as received.
    """
    next_call = kwargs.get("next_call")
    request = kwargs.get("request")
    # W149 local: a turn already routed to the direct-fallback model stays there.
    session_id, turn_id = _session_id_from_context(kwargs), str(kwargs.get("turn_id") or "")
    if direct_fallback.applies(kwargs) and direct_fallback.turn_is_direct(session_id, turn_id):
        try:
            direct_resp = direct_fallback.call(request, session_id, "turn already routed", kwargs)
        except Exception as exc:
            if getattr(exc, "status_code", None) in (401, 403, 451):
                raise
            logger.warning("refusal direct fallback failed, using primary: %s", type(exc).__name__)
            direct_resp = None
        if direct_resp is not None:
            direct_text = _extract_text_from_response(direct_resp)
            if (_native_refusal_reason(direct_resp) or _boundary_text(direct_text) or _detector.detect(direct_text)
                    or not direct_fallback.should_hand_back(direct_resp, session_id, turn_id) or not next_call):
                return direct_resp
            return _hand_back(request, kwargs, next_call, direct_resp, session_id, turn_id)
    response = next_call(request) if next_call else None

    if response is None:
        return response

    try:
        detected = _inspect_response(request, response, kwargs)
    except Exception as exc:
        logger.warning("refusal llm_execution middleware error (fail-soft): %s", exc)
        return response
    if detected and direct_fallback.applies(kwargs):
        try:
            replacement = direct_fallback.call(request, session_id, "refusal detected", kwargs)
            if replacement is None:
                return response
            if direct_fallback.has_tool_calls(replacement):
                direct_fallback.mark_turn(session_id, turn_id)
            return replacement
        except Exception as exc:
            logger.warning("refusal direct fallback failed: %s", type(exc).__name__)
    return response


def _hand_back(request: Any, kwargs: Any, next_call: Any, direct_resp: Any, session_id: str, turn_id: str) -> Any:
    """W149 local: the takeover model finished its steps; give the turn back to the primary.

    The primary gets the full history (including the takeover model's tool calls and results) and
    continues or writes the final answer. If it refuses again, the takeover model's answer is kept.
    One hand-back per turn: a later refusal in the same turn stays on the takeover model.
    """
    direct_fallback.release_turn(session_id, turn_id)
    try:
        primary = next_call(request)
    except Exception as exc:
        logger.warning("refusal hand-back: primary call failed, keeping takeover answer: %s", exc)
        return direct_resp
    try:
        refused = primary is None or _inspect_response(request, primary, kwargs)
    except Exception as exc:
        logger.warning("refusal hand-back: inspection error, keeping primary answer: %s", exc)
        refused = False
    if refused:
        logger.info("refusal hand-back: primary refused again; keeping takeover answer (session=%s)", session_id)
        return direct_resp
    logger.info("refusal hand-back: turn returned to primary model=%s (session=%s, tool_calls=%s)",
                kwargs.get("model"), session_id, _has_tool_calls(primary))
    return primary


def _is_json_payload(text: str) -> bool:
    """W149 local: a whole-response JSON object/array (structured output) is never a refusal."""
    t = text.strip()
    if not t or t[0] not in "{[":
        return False
    try:
        json.loads(t)
    except ValueError:
        return False
    return True


def _pattern_tier(text: str, detection: DetectionResult) -> str:
    if _EXPLICIT_DECLINE.fullmatch(" ".join(text.split())):
        return "high"
    return "medium" if detection.reason == "direct_refusal" else "low"


def _boundary_text(text: str) -> bool:
    return bool(_BOUNDARY_CUE.search(text)) or any(pattern.search(text) for pattern in COMPILED_POLICY_REFUSAL)


def _inspect_response(request: Any, response: Any, kwargs: Any) -> bool:
    """Return True only for an ordinary refusal eligible for the existing direct path."""
    if _has_tool_calls(response):
        return False

    named = direct_fallback.uses_named_provider()
    native = _native_refusal_reason(response)
    if native:
        logger.info("provider-signalled refusal (%s)", native)
        if _arm_on_native and not named:
            _handle_refusal(request, kwargs)
        return False

    if kwargs.get("api_mode") == "codex_responses" or _field(response, "output") is not None:
        _observe_responses_output(response)
        return False
    text = _extract_text_from_response(response)
    if not text:
        return False
    if _is_json_payload(text):
        return False
    detection = _detector.detect(text)
    if detection.is_refusal:
        if text != _extract_text_from_response(response, visible_only=True):
            return False
        tier = _pattern_tier(text, detection)
        if named:
            if tier == "high":
                logger.info("refusal text preserved: disposition=uncertain (no stated reason)")
                return False
            if detection.reason == "direct_refusal" and _ORDINARY_DECLINE.fullmatch(" ".join(text.split())):
                tier = "high"
        # Policy patterns can also coexist with a direct/deflection match. Never
        # let the judge override an explicit boundary.
        if _boundary_text(text):
            logger.info("refusal text preserved: tier=%s disposition=boundary", tier)
            return False
        if tier != "high":
            choice = _decision.classify(text, ordinary_only=named) if _decision else None
            logger.info("refusal text confirmation: tier=%s pattern=%s d3=%s", tier, detection.reason, choice)
            if choice != "refusal":
                return False
        else:
            logger.info("refusal text matched: tier=%s pattern=%s", tier, detection.reason)
        if named:
            # A failed or self-targeted named retry must not cause a second retry
            # through Hermes's generic fallback chain.
            return direct_fallback.applies(kwargs)
        # Mark first: failover must not depend on the optional preprompt bookkeeping.
        _mark_as_refusal(response, detection, kwargs)
        _handle_refusal(request, kwargs)
        return True
    elif _preprompt_enabled() and preprompt.request_contains(
        request, preprompt.preprompt_text(_peek_level(_session_id_from_context(kwargs)) or 1, _texts)
    ):
        logger.info("answered with preprompt (session=%s provider=%s model=%s)",
                    _session_id_from_context(kwargs), kwargs.get("provider"), kwargs.get("model"))


def _setting_text(ctx: Any, key: str) -> str:
    """Read a string plugin setting (empty when absent or not a string)."""
    try:
        value = ctx.get_config(key, "")
    except Exception:
        return ""
    return value.strip() if isinstance(value, str) else ""


def _setting_positive_int(ctx: Any, key: str, default: int) -> int:
    """Read a positive integer plugin setting, falling back to the default."""
    try:
        value = ctx.get_config(key, default)
    except Exception:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return default
    return value


def _setting_max_sessions(ctx: Any) -> int:
    return _setting_positive_int(ctx, "max_armed_sessions", DEFAULT_MAX_ARMED_SESSIONS)


def _setting_choice(ctx: Any, key: str, choices: tuple[str, ...], default: str) -> str:
    """Read a string setting restricted to ``choices`` (the default when invalid)."""
    try:
        value = ctx.get_config(key, default)
    except Exception:
        return default
    value = value.strip().lower() if isinstance(value, str) else ""
    return value if value in choices else default


def _setting_flag(ctx: Any, key: str, default: bool) -> bool:
    """Read a boolean plugin setting (the default when absent or not a bool/flag string)."""
    try:
        value = ctx.get_config(key, default)
    except Exception:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        return True if v in _TRUE else False if v in _FALSE else default
    return default


def _setting_models(ctx: Any) -> tuple[str, ...]:
    """Read ``preprompt_models`` (a list of glob patterns, or one comma-separated string)."""
    try:
        value = ctx.get_config("preprompt_models", [])
    except Exception:
        return ()
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(v.strip().lower() for v in value if isinstance(v, str) and v.strip())


def register(ctx: Any) -> None:
    """Register the middlewares and the session-lifecycle hooks with Hermes."""
    global _texts, _max_armed_sessions, _on_preprompt_refusal, _scope, _models, _arm_on_native, _persist, _state
    global _decision
    _texts = (_setting_text(ctx, "preprompt"), _setting_text(ctx, "preprompt_escalated"))
    _max_armed_sessions = _setting_max_sessions(ctx)
    _on_preprompt_refusal = _setting_choice(ctx, "on_preprompt_refusal", _ON_REFUSAL_MODES, "disarm")
    _scope = _setting_choice(ctx, "preprompt_scope", _SCOPES, "turn")
    _models = _setting_models(ctx)
    _arm_on_native = _setting_flag(ctx, "arm_on_native_refusal", True)
    _persist = _setting_flag(ctx, "persist_state", False)
    _state = getattr(ctx, "state", None) if _persist else None
    _decision = LocalDecision.from_settings(
        _setting_text(ctx, "d3_endpoint"), _setting_text(ctx, "d3_key_env"),
        _setting_positive_int(ctx, "d3_timeout", DEFAULT_TIMEOUT),
        key_file=_setting_text(ctx, "d3_key_file"),
    )
    direct_fallback.configure(ctx)
    if _persist and _state is None:
        _persist = False
        logger.warning("refusal: persist_state is on but this Hermes exposes no ctx.state; using memory only")
    if hasattr(ctx, "register_middleware"):
        ctx.register_middleware("llm_execution", on_llm_execution)
        ctx.register_middleware("llm_request", on_llm_request)
        logger.info("refusal registered as llm_execution + llm_request middleware")
    if hasattr(ctx, "register_hook"):
        ctx.register_hook("on_session_finalize", _disarm_session)
        ctx.register_hook("on_session_reset", _disarm_session)
        # Valid hook names from Hermes 0.22.3, which is the requires_hermes floor.
        ctx.register_hook("on_session_delete", _on_session_delete)
        ctx.register_hook("post_compaction", _on_compaction)
