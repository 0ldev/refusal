"""Responses <-> Chat Completions bridge for the direct fallback route.

Hermes sends ``codex_responses`` primaries an OpenAI Responses payload
(``instructions`` + ``input[]`` + Responses-shaped tools). The configured direct
fallback route is a Chat Completions endpoint, so the request is translated to
chat messages/tools before the call and the ChatCompletion result is returned as
a Responses-shaped object that Hermes's Responses transport can normalize.

The response item builders and function-call id helper come from Hermes's
``codex_responses_adapter``; no Hermes core code is modified.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    value = getattr(obj, name, None)
    if value is None and hasattr(obj, "model_extra"):
        extra = obj.model_extra
        if isinstance(extra, dict) and name in extra:
            return extra[name]
    return value if value is not None else default


def _part_text(part: Any) -> str:
    if isinstance(part, str):
        return part
    kind = _field(part, "type")
    if kind == "refusal":
        text = _field(part, "refusal")
        if not isinstance(text, str) or not text:
            text = _field(part, "text")
    else:
        text = _field(part, "text")
        if not isinstance(text, str) or not text:
            text = _field(part, "input_text")
    return text if isinstance(text, str) else ""


def _image_part(part: Any) -> dict[str, Any] | None:
    raw = _field(part, "image_url")
    detail = _field(part, "detail")
    if isinstance(raw, dict):
        detail = raw.get("detail", detail)
        raw = raw.get("url")
    else:
        raw = _field(raw, "url", raw) if raw is not None else None
    if not isinstance(raw, str) or not raw:
        return None
    image: dict[str, Any] = {"url": raw}
    if isinstance(detail, str) and detail:
        image["detail"] = detail
    return {"type": "image_url", "image_url": image}


def _chat_content(content: Any, *, role: str = "user") -> Any:
    """Responses content (string or typed parts) -> Chat Completions content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        return str(content)

    parts: list[dict[str, Any]] = []
    texts: list[str] = []
    has_image = False
    for part in content:
        if isinstance(part, str):
            if part:
                texts.append(part)
                parts.append({"type": "text", "text": part})
            continue
        kind = _field(part, "type")
        if kind == "input_image" or (kind is None and _field(part, "image_url") is not None):
            image = _image_part(part)
            if image is not None:
                has_image = True
                parts.append(image)
            continue
        text = _part_text(part)
        if text:
            texts.append(text)
            parts.append({"type": "text", "text": text})

    if has_image and role == "user":
        return parts
    if has_image:
        return "\n".join([*texts, "[image omitted]"]) if texts else "[image omitted]"
    return "\n".join(texts)


def _tool_result_content(content: Any) -> tuple[str, list[dict[str, Any]]]:
    """Split a Responses tool output into Chat tool text and image parts.

    ``ChatCompletionToolMessageParam.content`` accepts only a string or text parts,
    so images are returned separately to be attached to a following user message.
    """
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if not isinstance(content, (list, tuple)):
        return str(content), []
    texts: list[str] = []
    images: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            if part:
                texts.append(part)
            continue
        kind = _field(part, "type")
        if kind == "input_image" or (kind is None and _field(part, "image_url") is not None):
            image = _image_part(part)
            if image is not None:
                images.append(image)
            continue
        text = _part_text(part)
        if text:
            texts.append(text)
    return "\n".join(texts), images


def _tool_image_message(pending: list[tuple[str, list[dict[str, Any]]]]) -> dict[str, Any] | None:
    """Build one multimodal user message carrying tool-returned images as tool data."""
    entries = [(call_id, image) for call_id, images in pending for image in images]
    if not entries:
        return None
    parts: list[dict[str, Any]] = []
    total = len(entries)
    for index, (call_id, image) in enumerate(entries, start=1):
        parts.append({
            "type": "text",
            "text": f"[tool data: image {index} of {total} returned by tool call {call_id}]",
        })
        parts.append(image)
    return {"role": "user", "content": parts}


def _responses_input_to_messages(request: Any) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []

    def add_message(role: str, content: Any) -> None:
        if role == "developer":
            role = "system"
        if role == "system" and messages and messages[-1].get("role") == "system":
            previous = messages[-1].get("content")
            if isinstance(previous, str) and isinstance(content, str) and previous and content:
                messages[-1]["content"] = f"{previous}\n\n{content}"
                return
        messages.append({"role": role, "content": content})

    instructions = _field(request, "instructions")
    if isinstance(instructions, str) and instructions.strip():
        add_message("system", instructions)

    raw_input = _field(request, "input")
    if isinstance(raw_input, str):
        add_message("user", raw_input)
        return messages

    pending_tool_calls: list[dict[str, Any]] = []
    pending_tool_images: list[tuple[str, list[dict[str, Any]]]] = []

    def flush_tool_calls() -> None:
        if not pending_tool_calls:
            return
        if messages and messages[-1].get("role") == "assistant" and "tool_calls" not in messages[-1]:
            messages[-1]["tool_calls"] = list(pending_tool_calls)
            if messages[-1].get("content") is None:
                messages[-1]["content"] = ""
        else:
            messages.append({"role": "assistant", "content": "", "tool_calls": list(pending_tool_calls)})
        pending_tool_calls.clear()

    def flush_tool_images() -> None:
        if not pending_tool_images:
            return
        message = _tool_image_message(pending_tool_images)
        pending_tool_images.clear()
        if message is not None:
            messages.append(message)

    def add_tool_output(call_id: Any, output: Any) -> None:
        text, images = _tool_result_content(output)
        messages.append({"role": "tool", "tool_call_id": str(call_id), "content": text})
        if images:
            pending_tool_images.append((str(call_id), images))

    for item in raw_input if isinstance(raw_input, (list, tuple)) else ():
        kind = _field(item, "type")
        role = _field(item, "role")
        if kind in ("reasoning", "compaction", "item_reference"):
            continue
        if kind in ("function_call", "custom_tool_call"):
            flush_tool_images()
            name = _field(item, "name") or ""
            arguments = _field(item, "arguments") if kind == "function_call" else _field(item, "input")
            if isinstance(arguments, (dict, list)):
                arguments = json.dumps(arguments, ensure_ascii=False)
            if arguments is None:
                arguments = ""
            if not isinstance(arguments, str):
                arguments = str(arguments)
            call_id = _field(item, "call_id") or _field(item, "id")
            if not isinstance(call_id, str) or not call_id:
                call_id = f"call_{len(messages)}_{len(pending_tool_calls)}"
            pending_tool_calls.append({
                "id": call_id,
                "type": "function",
                "function": {"name": str(name), "arguments": arguments},
            })
            continue
        flush_tool_calls()
        if kind in ("function_call_output", "custom_tool_call_output"):
            call_id = _field(item, "call_id") or _field(item, "id") or ""
            add_tool_output(call_id, _field(item, "output"))
            continue
        if role == "tool":
            add_tool_output(_field(item, "call_id") or "", _field(item, "content"))
            continue
        flush_tool_images()
        if role in ("user", "assistant", "system", "developer"):
            add_message(role, _chat_content(_field(item, "content"), role=role))
            continue
        if kind is None:
            continue
        # Unknown Responses item kinds (built-in tool calls, etc.) are not sent to Chat Completions.
    flush_tool_calls()
    flush_tool_images()
    return messages


def _chat_tools_from_responses(tools: Any) -> list[dict[str, Any]] | None:
    if not isinstance(tools, (list, tuple)):
        return None
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if tool is None:
            continue
        kind = _field(tool, "type")
        existing = _field(tool, "function")
        if kind == "function" and existing is not None and not isinstance(existing, str):
            fn = {}
            for key in ("name", "description", "parameters", "strict"):
                value = _field(existing, key)
                if value is not None:
                    fn[key] = value
        elif kind in ("function", None):
            name = _field(tool, "name")
            if not isinstance(name, str) or not name:
                continue
            fn = {
                "name": name,
                "description": _field(tool, "description", "") or "",
                "parameters": _field(tool, "parameters") or {"type": "object", "properties": {}},
            }
            strict = _field(tool, "strict")
            if isinstance(strict, bool):
                fn["strict"] = strict
        else:
            continue
        if not isinstance(fn.get("name"), str) or not fn["name"]:
            continue
        converted.append({"type": "function", "function": fn})
    return converted or None


def _chat_tool_choice(value: Any) -> Any:
    """Convert a Responses named function tool_choice to the Chat Completions shape."""
    if _field(value, "type") != "function":
        return value
    existing = _field(value, "function")
    name = _field(existing, "name") if existing is not None and not isinstance(existing, str) else _field(value, "name")
    if not isinstance(name, str) or not name:
        return value
    return {"type": "function", "function": {"name": name}}


def to_chat_request(request: Any, model: str) -> dict[str, Any]:
    """Build the Chat Completions request fields from a Responses payload."""
    body: dict[str, Any] = {"messages": _responses_input_to_messages(request)}
    tools = _chat_tools_from_responses(_field(request, "tools"))
    if tools:
        body["tools"] = tools
    for key in ("tool_choice", "parallel_tool_calls"):
        value = _field(request, key)
        if value is not None:
            body[key] = _chat_tool_choice(value) if key == "tool_choice" else value
    max_tokens = _field(request, "max_output_tokens")
    if max_tokens is None:
        max_tokens = _field(request, "max_tokens")
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    max_completion_tokens = _field(request, "max_completion_tokens")
    if max_completion_tokens is not None:
        body["max_completion_tokens"] = max_completion_tokens
    return body


def _as_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{str(key): _as_namespace(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return [_as_namespace(item) for item in value]
    return value


def _message_item(content: list[dict[str, Any]], *, status: str, phase: str) -> dict[str, Any]:
    try:
        from agent.codex_responses_adapter import _message_item as hermes_message_item

        return hermes_message_item(content, status=status, phase=phase)
    except Exception:
        return {"type": "message", "role": "assistant", "status": status, "phase": phase, "content": content}


def _function_call_id(call_id: str) -> str:
    try:
        from agent.codex_responses_adapter import _derive_responses_function_call_id

        return _derive_responses_function_call_id(call_id)
    except Exception:
        return f"fc_{call_id}"


def _responses_usage(usage: Any) -> Any:
    if usage is None:
        return None
    prompt = _field(usage, "prompt_tokens")
    if prompt is None:
        prompt = _field(usage, "input_tokens")
    completion = _field(usage, "completion_tokens")
    if completion is None:
        completion = _field(usage, "output_tokens")
    total = _field(usage, "total_tokens")
    prompt_details = _field(usage, "prompt_tokens_details") or _field(usage, "input_tokens_details")
    completion_details = _field(usage, "completion_tokens_details") or _field(usage, "output_tokens_details")
    cached = _field(prompt_details, "cached_tokens", 0) or 0
    reasoning = _field(completion_details, "reasoning_tokens", 0) or 0
    prompt_tokens = int(prompt or 0)
    output_tokens = int(completion or 0)
    return SimpleNamespace(
        input_tokens=prompt_tokens,
        output_tokens=output_tokens,
        total_tokens=int(total or (prompt_tokens + output_tokens)),
        input_tokens_details=SimpleNamespace(cached_tokens=int(cached or 0)),
        output_tokens_details=SimpleNamespace(reasoning_tokens=int(reasoning or 0)),
    )


def from_chat_response(response: Any, model: str) -> Any:
    """Return a Responses-shaped object for a ChatCompletion from the direct route."""
    choices = _field(response, "choices") or []
    choice = choices[0] if choices else None
    message = _field(choice, "message") if choice is not None else None
    content = _field(message, "content")
    if isinstance(content, (list, tuple)):
        content = _chat_content(content, role="assistant")
    if content is None:
        content = ""
    elif not isinstance(content, str):
        content = str(content)

    refusal = _field(message, "refusal")
    tool_calls = _field(message, "tool_calls") or _field(message, "function_call")
    if isinstance(tool_calls, dict):
        tool_calls = [tool_calls]
    finish_reason = _field(choice, "finish_reason") if choice is not None else None
    truncated = finish_reason == "length"
    filtered = finish_reason == "content_filter"
    item_status = "incomplete" if (truncated or filtered) else "completed"

    output: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    if content:
        parts.append({"type": "output_text", "text": content})
    if isinstance(refusal, str) and refusal.strip():
        parts.append({"type": "refusal", "refusal": refusal})
    if parts:
        output.append(_message_item(parts, status=item_status, phase="final_answer"))
    elif truncated and not tool_calls:
        output.append(_message_item([], status=item_status, phase="final_answer"))

    for tool_call in tool_calls or ():
        function = _field(tool_call, "function") or tool_call
        name = _field(function, "name") or ""
        arguments = _field(function, "arguments")
        if isinstance(arguments, (dict, list)):
            arguments = json.dumps(arguments, ensure_ascii=False)
        if arguments is None:
            arguments = "{}"
        if not isinstance(arguments, str):
            arguments = str(arguments)
        call_id = _field(tool_call, "id") or _field(tool_call, "call_id") or ""
        if not isinstance(call_id, str) or not call_id:
            call_id = f"call_{len(output)}"
        output.append({
            "type": "function_call",
            "id": _function_call_id(call_id),
            "call_id": call_id,
            "name": str(name),
            "arguments": arguments,
            "status": "incomplete" if truncated else "completed",
        })

    status = "incomplete" if (truncated or filtered) else "completed"
    if filtered:
        incomplete_details = {"reason": "content_filter"}
    elif truncated:
        incomplete_details = {"reason": "max_output_tokens"}
    else:
        incomplete_details = None
    payload = {
        "id": _field(response, "id") or "resp_direct_fallback",
        "model": _field(response, "model") or model,
        "status": status,
        "output": output,
        "output_text": content,
        "incomplete_details": incomplete_details,
        "usage": _responses_usage(_field(response, "usage")),
        "error": None,
    }
    return _as_namespace(payload)
