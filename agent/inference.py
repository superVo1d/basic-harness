"""LLM inference.

The loop speaks Chat Completions and calls `provider()`. The provider owns the
HTTP client. Responses helpers below stay for the wire-format tests.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
import logging
from typing import Any

from agent.config import Settings


logger = logging.getLogger(__name__)


@dataclass
class ModelResponse:
    """One model step, already folded back into a Chat Completions assistant message."""

    output_text: str
    message: dict
    usage: dict


def to_responses_input(messages: list[dict]) -> list[dict]:
    """Chat Completions transcript → Responses `input` items.

    Assistant `tool_calls` become `function_call` items and `role: "tool"` rows become
    `function_call_output`. Role messages stay role messages: the local server already
    accepts that shape for system, user, and assistant text.
    """
    items: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "tool":
            call_id = msg.get("tool_call_id") or msg.get("id")
            if not call_id:
                logger.warning("dropping tool row with no tool_call_id")
                continue
            items.append({
                "type": "function_call_output",
                "call_id": call_id,
                "output": "" if msg.get("content") is None else str(msg.get("content")),
            })
            continue
        if role not in ("system", "user", "assistant"):
            logger.warning("dropping message with role %r", role)
            continue
        content = _responses_content(msg.get("content"), role)
        tool_calls = msg.get("tool_calls") or []
        # An empty assistant bubble between reasoning and a function_call is rejected
        # by strict Responses servers, so text is omitted when the step is tools only.
        if content or not tool_calls:
            items.append({"role": role, "content": content})
        for index, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            call_id = tc.get("id") or tc.get("call_id") or f"call_{index}"
            arguments = fn.get("arguments")
            if not isinstance(arguments, str):
                arguments = json.dumps(
                    arguments if arguments is not None else {}, ensure_ascii=False)
            items.append({
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            })
    return items


def to_responses_tools(tools: list[dict] | None) -> list[dict]:
    """Accept either Responses function tools or Chat Completions `{function: ...}` tools."""
    converted: list[dict] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if "name" not in tool else None
        if isinstance(fn, dict) and fn.get("name"):
            converted.append({
                "type": "function",
                "name": fn["name"],
                "description": fn.get("description") or "",
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            })
            continue
        converted.append(tool)
    return converted


def from_responses(response: Any) -> ModelResponse:
    """Fold a Responses result into one assistant message plus token usage."""
    text = getattr(response, "output_text", None) or ""
    tool_calls = []
    for item in getattr(response, "output", None) or []:
        if _item_type(item) != "function_call":
            continue
        name = _item_get(item, "name")
        if not name:
            continue
        arguments = _item_get(item, "arguments")
        if arguments is None:
            arguments = "{}"
        elif not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        call_id = _item_get(item, "call_id") or _item_get(item, "id")
        tool_calls.append({
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        })
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ModelResponse(output_text=text, message=message, usage=_usage_dict(getattr(response, "usage", None)))


def provider(model: str | None = None):
    """The configured provider. `model` overrides the agent model."""
    from agent.provider import OpenAIProvider

    settings = Settings()
    sampling = {}
    if model is None:
        sampling = {
            key: value for key, value in {
                "temperature": settings.agent_temperature,
                "top_p": settings.agent_top_p,
                "presence_penalty": settings.agent_presence_penalty,
                "reasoning_effort": settings.agent_reasoning_effort,
            }.items() if value is not None
        }
        extra = {
            key: value for key, value in {
                "top_k": settings.agent_top_k,
                "repeat_penalty": settings.agent_repeat_penalty,
            }.items() if value is not None
        }
        if extra:
            sampling["extra_body"] = extra
    return OpenAIProvider(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=model or settings.agent_model,
        proxy_url=settings.proxy_url,
        sampling=sampling,
    )


def call_model(messages: list[dict], tools: list[dict]) -> ModelResponse:
    """Call the agent model. `messages` are Chat Completions rows."""
    return provider().complete(messages, tools)


def call_vqa_model(messages: list[dict]) -> ModelResponse:
    """Call the vision model. `messages` are Chat Completions rows."""
    return provider(Settings().vision_model).complete(messages)


def iter_model(messages: list[dict], tools: list[dict]) -> Iterator[tuple]:
    """Stream one agent-model step.

    Yields `("token", text)` as answer text arrives, then `("response", ModelResponse)`.
    If the server rejects streaming, one non-stream call is used and the whole answer
    is a single token. A failure after tokens have started is not retried.
    """
    yield from provider().stream(messages, tools)


def _iter_response_events(events) -> Iterator[tuple]:
    """Responses stream events → token pieces, then the folded assistant message."""
    final = None
    for event in events:
        etype = _item_get(event, "type", "")
        if etype == "response.output_text.delta":
            delta = _item_get(event, "delta", "") or ""
            if delta:
                yield ("token", delta)
            continue
        if etype == "response.failed":
            failed = _item_get(event, "response")
            err = _item_get(failed, "error") if failed is not None else None
            message = _item_get(err, "message", None) if err is not None else None
            raise ValueError(f"An error occurred: {
                             message or err or 'response failed'}")
        if etype in ("response.completed", "response.incomplete"):
            final = _item_get(event, "response")
    if final is None:
        raise ValueError("An error occurred: stream ended without a response")
    yield ("response", from_responses(final))


def _responses_content(content: Any, role: str) -> Any:
    """String content passes through. A chat parts list becomes Responses parts."""
    if content is None:
        return ""
    if not isinstance(content, list):
        return content
    text_type = "output_text" if role == "assistant" else "input_text"
    parts: list[dict] = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": text_type, "text": part})
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype in ("text", "input_text", "output_text"):
            parts.append({"type": text_type, "text": part.get("text") or ""})
        elif ptype in ("image_url", "input_image"):
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if url:
                parts.append({"type": "input_image", "image_url": url})
    return parts


def _item_type(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("type") or "")
    return str(getattr(item, "type", "") or "")


def _item_get(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _usage_dict(usage: Any) -> dict:
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if isinstance(usage, dict):
        data = usage
    else:
        data = {
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        }
    incoming = int(data.get("input_tokens") or data.get("prompt_tokens") or 0)
    outgoing = int(data.get("output_tokens") or data.get("completion_tokens") or 0)
    total = int(data.get("total_tokens") or (incoming + outgoing))
    return {"input_tokens": incoming, "output_tokens": outgoing, "total_tokens": total}
