"""Shared HTTP plumbing for every route module.

Nothing here knows about sessions or chat. It only turns requests into
responses, keeps one lock per session, and streams events as SSE.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
import json
import re

from aiohttp import web

from agent import loop as agent_loop


ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
    "Access-Control-Allow-Headers": (
        "Content-Type, Authorization, X-Session-Id"
    ),
    "Access-Control-Expose-Headers": "X-Session-Id",
}
_LOCKS: dict[str, asyncio.Lock] = {}
LIVE_TRANSCRIPTS: dict[tuple[str | None, str], object] = {}

# Subagent turns inherit the loop that owns the server's async connections.
_child_workers: ThreadPoolExecutor | None = None
turn_event_loop: ContextVar[asyncio.AbstractEventLoop | None] = ContextVar(
    "turn_event_loop", default=None,
)
turn_event_emitter = ContextVar("turn_event_emitter", default=None)


def lock(session_id: str) -> asyncio.Lock:
    current = _LOCKS.get(session_id)
    if current is None:
        current = asyncio.Lock()
        _LOCKS[session_id] = current
    return current


def clear_locks() -> None:
    _LOCKS.clear()


def child_workers() -> ThreadPoolExecutor:
    """Pool for subagent turns. Its size is the subagent cap."""
    global _child_workers
    if _child_workers is None:
        from agent.config import Settings

        _child_workers = ThreadPoolExecutor(
            max_workers=Settings().max_subagent_workers,
            thread_name_prefix="subagent",
        )
    return _child_workers


def error(
    message: str,
    status: int,
    *,
    err_type: str = "invalid_request_error",
    code: str | None = None,
    headers: dict | None = None,
) -> web.Response:
    payload = {"message": message, "type": err_type}
    if code:
        payload["code"] = code
    merged = {**CORS, **(headers or {})}
    return web.json_response({"error": payload}, status=status, headers=merged)


def text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in ("text", "input_text"):
                    parts.append(str(item.get("text") or ""))
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(part for part in parts if part)
    return str(content)


def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return False


def usage(value: dict) -> dict:
    return {
        "prompt_tokens": int(value.get("input_tokens") or 0),
        "completion_tokens": int(value.get("output_tokens") or 0),
        "total_tokens": int(value.get("total_tokens") or 0),
    }


def named(event: str, payload: dict) -> bytes:
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n".encode()


def stream_response(request: web.Request, headers: dict) -> web.StreamResponse:
    return web.StreamResponse(
        status=200,
        headers={
            **CORS,
            **headers,
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def body(request: web.Request):
    if request.content_length in (0, None) and request.method != "POST":
        return {}, None
    try:
        payload = await request.json()
    except Exception:
        if request.content_length in (0, None):
            return {}, None
        return None, error("Invalid JSON in request body", 400)
    if not isinstance(payload, dict):
        return None, error("Request body must be a JSON object", 400)
    return payload, None


async def events(session, cancel=None):
    """Bridge the synchronous agent stream into an async event stream."""

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def produce() -> None:
        token = turn_event_loop.set(loop)
        emitter = turn_event_emitter.set(
            lambda event: loop.call_soon_threadsafe(queue.put_nowait, event),
        )
        try:
            for event in agent_loop.stream_agent(session, cancel=cancel):
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            turn_event_emitter.reset(emitter)
            turn_event_loop.reset(token)
            loop.call_soon_threadsafe(queue.put_nowait, None)

    key = (session.user_id, session.id)
    LIVE_TRANSCRIPTS[key] = session
    if session.role == "subagent":
        # Parents may occupy all default executor workers while awaiting children.
        worker = loop.run_in_executor(child_workers(), copy_context().run, produce)
    else:
        worker = asyncio.create_task(asyncio.to_thread(produce))
    saved = False
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            if item["kind"] == "done":
                saved = await session.save()
            yield item
    finally:
        if cancel is not None:
            cancel.set()
        try:
            await worker
            if not saved:
                await session.save()
        finally:
            LIVE_TRANSCRIPTS.pop(key, None)
