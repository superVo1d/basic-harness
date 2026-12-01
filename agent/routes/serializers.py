"""Response shapes shared by the route modules."""

from __future__ import annotations

import time

from agent.discovery import shown_call
from agent.http.common import usage as _usage
from agent.mcp import display_name


def turn_status(result: dict) -> str:
    if result.get("timed_out"):
        return "failed"
    if result.get("interrupted"):
        return "cancelled"
    if result.get("failed"):
        return "failed"
    if result.get("partial") or not result.get("completed", True):
        return "incomplete"
    return "completed"


def response_status(result: dict) -> str:
    status = turn_status(result)
    if status in ("incomplete", "cancelled", "failed"):
        return status
    return "completed"


def response_usage(value: dict) -> dict:
    mapped = _usage(value)
    return {
        "input_tokens": mapped["prompt_tokens"],
        "output_tokens": mapped["completion_tokens"],
        "total_tokens": mapped["total_tokens"],
    }


def empty_result(
    session_id: str, *, error: str | None = None, cancelled: bool = False
) -> dict:
    return {
        "final_response": "",
        "messages": [],
        "completed": False,
        "partial": False,
        "failed": error is not None,
        "interrupted": cancelled,
        "timed_out": False,
        "error": error,
        "turn_exit_reason": "cancelled" if cancelled else "model_error",
        "usage": {},
        "duration_ms": 0,
        "rounds": [],
        "session_id": session_id,
    }


def session_row(session) -> dict:
    created = session.created_at
    if not isinstance(created, str):
        created = created.isoformat()
    return {
        "id": session.id,
        "title": session.title,
        "created_at": created,
        "messages": len(session.history),
        "goal": session.goal,
        "mcp": session.mcp,
        "profile": session.profile,
        "parent_id": session.parent_id,
        "role": session.role,
        "delegation_depth": session.delegation_depth,
    }


def turn_body(session_id: str, result: dict) -> dict:
    body = {
        "session_id": session_id,
        "status": turn_status(result),
        "output": result.get("final_response") or "",
        "usage": response_usage(result.get("usage") or {}),
        "duration_ms": int(result.get("duration_ms") or 0),
        "rounds": list(result.get("rounds") or []),
    }
    if result.get("error"):
        body["error"] = result["error"]
    return body


def run_body(run) -> dict:
    body = {
        "object": "agent.run",
        "run_id": run.id,
        "status": run.status,
        "session_id": run.session_id,
        "model": run.model,
        "created": run.created,
        "output": run.output,
        "usage": run.usage,
    }
    if run.error:
        body["error"] = run.error
    return body


def with_tool_titles(session_id: str, history: list) -> list:
    """Copy tool calls for the client, adding the MCP title beside the call id."""
    rows = []
    for message in history:
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        if not isinstance(calls, list):
            rows.append(message)
            continue
        copied = []
        changed = False
        for call in calls:
            if not isinstance(call, dict):
                copied.append(call)
                continue
            function = call.get("function") if isinstance(
                call.get("function"), dict) else {}
            raw_name = function.get("name") or ""
            raw_args = (
                function.get("arguments")
                if isinstance(function.get("arguments"), str)
                else ""
            )
            label, _preview = shown_call(str(raw_name), raw_args)
            title = display_name(session_id, label)
            if title and title != label:
                copied.append({**call, "title": title})
                changed = True
            else:
                copied.append(call)
        rows.append({**message, "tool_calls": copied} if changed else message)
    return rows


def tool_payload(event: dict) -> dict:
    payload = {
        "tool": event.get("name") or "",
        "call_id": event.get("call_id") or "",
    }
    title = event.get("title") or ""
    if isinstance(title, str) and title:
        payload["title"] = title
    if event.get("preview"):
        payload["preview"] = event["preview"]
    if event.get("error"):
        payload["error"] = event["error"]
    return payload


def output(result: dict) -> list[dict]:
    items = []
    for msg in result.get("messages") or []:
        role = msg.get("role")
        if role == "assistant":
            calls = msg.get("tool_calls") or []
            content = msg.get("content") if isinstance(msg.get("content"), str) else ""
            if content.strip() and calls:
                items.append(message_item(content))
            for call in calls:
                function = call.get("function") or {}
                items.append(
                    {
                        "type": "function_call",
                        "status": "completed",
                        "name": function.get("name") or "",
                        "arguments": function.get("arguments") or "",
                        "call_id": call.get("id") or "",
                    }
                )
            if not calls:
                items.append(message_item(content))
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "status": "completed",
                    "call_id": msg.get("tool_call_id") or "",
                    "output": msg.get("content") or "",
                }
            )
    if not any(item.get("type") == "message" for item in items):
        final = result.get("final_response") or ""
        if final:
            items.append(message_item(final))
    return items


def message_item(text: str) -> dict:
    return {
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text}],
    }


def response_record(
    session, result: dict, model: str, previous: str | None, *, response_id: str | None = None, created: int | None = None
) -> dict:
    return {
        "id": response_id or new_response_id(),
        "object": "response",
        "created": created if created is not None else int(time.time()),
        "status": response_status(result),
        "session_id": session.id,
        "model": model,
        "previous_response_id": previous,
        "output": output(result),
        "usage": response_usage(result.get("usage") or {}),
    }


def new_response_id() -> str:
    import uuid

    return f"resp_{uuid.uuid4().hex[:24]}"
