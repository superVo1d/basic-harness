"""Inference providers.

The loop speaks Chat Completions. A provider owns the wire format and returns
`ModelResponse`. Hermes declares the same split as a provider profile: the
transport reads the profile, the agent never sees the provider's request.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Iterator

from openai import OpenAI

from agent.inference import ModelResponse, _usage_dict

logger = logging.getLogger(__name__)

OPENAI_BASE_URL = "https://api.openai.com/v1"

# Model answers stream for minutes; the proxy handshake must still fail fast.
# The timeout is built here rather than reused from the SDK: the SDK's
# DEFAULT_TIMEOUT object breaks httpcore's SOCKS transport with a TypeError.
_MODEL_READ_TIMEOUT = 600.0
_MODEL_CONNECT_TIMEOUT = 10.0


def _http_client(proxy_url: str):
    """HTTP client for the model API, optionally through a proxy.

    Some networks reach the model only through the deployment proxy, so the
    OpenAI client gets its own transport when ``proxy_url`` is set.
    """
    if not proxy_url:
        return None
    import httpx

    return httpx.Client(
        proxy=proxy_url,
        timeout=httpx.Timeout(_MODEL_READ_TIMEOUT, connect=_MODEL_CONNECT_TIMEOUT),
    )


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class Provider(ABC):
    """One model behind one endpoint."""

    model: str

    @abstractmethod
    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> ModelResponse:
        """One non-streaming call."""

    def stream(self, messages: list[dict], tools: list[dict] | None = None) -> Iterator[tuple]:
        """Yield `("reasoning", text)` and `("token", text)`, then `("response", ModelResponse)`.

        The default provider makes one `complete` call and emits the whole
        answer as a single token.
        """
        folded = self.complete(messages, tools)
        reasoning = (folded.message or {}).get("reasoning_content") or ""
        if reasoning:
            yield ("reasoning", reasoning)
        if folded.output_text:
            yield ("token", folded.output_text)
        yield ("response", folded)


class OpenAIProvider(Provider):
    """An OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = OPENAI_BASE_URL,
        client: Any = None,
        proxy_url: str = "",
        sampling: dict[str, Any] | None = None,
    ):
        self.model = model
        self.sampling = sampling or {}
        self._client = client or OpenAI(
            base_url=base_url,
            api_key=api_key,
            http_client=_http_client(proxy_url),
        )

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> ModelResponse:
        response = self._client.chat.completions.create(**self._kwargs(messages, tools))
        choice = response.choices[0]
        return _from_chat_message(choice.message, getattr(response, "usage", None))

    def stream(self, messages: list[dict], tools: list[dict] | None = None) -> Iterator[tuple]:
        try:
            chunks = self._client.chat.completions.create(
                **self._kwargs(messages, tools), stream=True)
        except Exception as e:
            logger.warning("streaming unavailable, using one response: %s", e)
            yield from Provider.stream(self, messages, tools)
            return
        try:
            yield from _iter_chat_chunks(chunks)
        finally:
            closer = getattr(chunks, "close", None)
            if closer:
                closer()

    def _kwargs(self, messages: list[dict], tools: list[dict] | None) -> dict:
        kwargs = {"model": self.model, "messages": messages, **self.sampling}
        if tools:
            kwargs["tools"] = to_chat_tools(tools)
        return kwargs


def to_chat_tools(tools: list[dict] | None) -> list[dict]:
    """Responses function tools and Chat Completions tools both become Chat tools."""
    converted: list[dict] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            converted.append(tool)
            continue
        name = tool.get("name")
        if not name:
            continue
        converted.append({
            "type": "function",
            "function": {
                "name": name,
                "description": tool.get("description") or "",
                "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
            },
        })
    return converted


def _from_chat_message(message: Any, usage: Any = None) -> ModelResponse:
    text = _get(message, "content") or ""
    if not isinstance(text, str):
        text = ""
    row: dict = {"role": "assistant", "content": text}
    calls = [_tool_call(item) for item in (_get(message, "tool_calls") or [])]
    calls = [item for item in calls if item]
    if calls:
        row["tool_calls"] = calls
    row.update(_reasoning_fields(message))
    return ModelResponse(output_text=text, message=row, usage=_usage_dict(usage))


def _tool_call(item: Any, index: int = 0) -> dict | None:
    function = _get(item, "function") or {}
    name = _get(function, "name") or ""
    if not name and not _get(item, "id"):
        return None
    arguments = _get(function, "arguments") or "{}"
    return {
        "id": _get(item, "id") or f"call_{index}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _iter_chat_chunks(chunks) -> Iterator[tuple]:
    text: list[str] = []
    reasoning: list[str] = []
    details: dict[int, dict] = {}
    calls: dict[int, dict] = {}
    usage = None
    for chunk in chunks:
        usage = _get(chunk, "usage") or usage
        choices = _get(chunk, "choices") or []
        if not choices:
            continue
        delta = _get(choices[0], "delta")
        if delta is None:
            continue
        thought = _reasoning_text(delta)
        if thought:
            reasoning.append(thought)
            yield ("reasoning", thought)
        _absorb_details(details, _get(delta, "reasoning_details"))
        piece = _get(delta, "content") or ""
        if piece:
            text.append(piece)
            yield ("token", piece)
        for item in _get(delta, "tool_calls") or []:
            index = _get(item, "index")
            slot = calls.setdefault(
                index if index is not None else len(calls),
                {"id": "", "name": "", "arguments": ""},
            )
            if _get(item, "id"):
                slot["id"] = _get(item, "id")
            function = _get(item, "function") or {}
            if _get(function, "name"):
                slot["name"] += _get(function, "name")
            if _get(function, "arguments"):
                slot["arguments"] += _get(function, "arguments")
    message = {"role": "assistant", "content": "".join(text)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if details:
        message["reasoning_details"] = [details[index] for index in sorted(details)]
    built = []
    for index in sorted(calls):
        slot = calls[index]
        if not slot["name"]:
            continue
        built.append({
            "id": slot["id"] or f"call_{index}",
            "type": "function",
            "function": {
                "name": slot["name"],
                "arguments": slot["arguments"] or "{}",
            },
        })
    if built:
        message["tool_calls"] = built
    folded = _from_chat_message(message, usage)
    yield ("response", folded)


def _reasoning_fields(message: Any) -> dict:
    """Reasoning the next request has to echo. Text stays out of `content`."""
    fields: dict = {}
    content = _get(message, "reasoning_content")
    if isinstance(content, str) and content:
        fields["reasoning_content"] = content
    else:
        reasoning = _get(message, "reasoning")
        if isinstance(reasoning, str) and reasoning:
            fields["reasoning_content"] = reasoning
    details = _get(message, "reasoning_details")
    if details:
        fields["reasoning_details"] = details
    return fields


def _reasoning_text(delta: Any) -> str:
    """Visible reasoning in this chunk. Details are not added when the string is set."""
    for key in ("reasoning", "reasoning_content"):
        value = _get(delta, key)
        if isinstance(value, str) and value:
            return value
    return _details_text(_get(delta, "reasoning_details"))


def _details_text(details: Any) -> str:
    parts = []
    for item in details or []:
        text = _get(item, "text")
        if isinstance(text, str) and text:
            parts.append(text)
            continue
        summary = _get(item, "summary")
        if isinstance(summary, str) and summary:
            parts.append(summary)
    return "".join(parts)


def _absorb_details(slots: dict, details: Any) -> None:
    for offset, item in enumerate(details or []):
        index = _get(item, "index")
        if not isinstance(index, int):
            index = offset
        slot = slots.setdefault(index, {})
        kind = _get(item, "type")
        if kind and "type" not in slot:
            slot["type"] = kind
        text = _get(item, "text")
        if isinstance(text, str) and text:
            slot["text"] = slot.get("text", "") + text
        summary = _get(item, "summary")
        if isinstance(summary, str) and summary:
            slot["summary"] = slot.get("summary", "") + summary
        for key in ("format", "id", "signature", "data"):
            value = _get(item, key)
            if value:
                slot[key] = value
