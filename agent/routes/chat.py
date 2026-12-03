"""Chat turn routes."""

from __future__ import annotations

from contextlib import aclosing
import logging

from aiohttp import web

from agent.goal import apply_turn_goal
from agent.http.common import (
    body,
    error,
    events,
    lock,
    named,
    stream_response,
)
from agent.routes.common import apply_instructions, start_transcript, stored, turn
from agent.routes.serializers import (
    empty_result,
    tool_payload,
    turn_body,
    turn_status,
)
from agent.schemas.request import ChatInput
from agent.turns import TURNS


logger = logging.getLogger(__name__)


def register(app: web.Application) -> None:
    app.router.add_post("/api/v1/sessions/{session_id}/chat", handle_chat)
    app.router.add_post("/api/v1/sessions/{session_id}/chat/stream", handle_chat_stream)


async def handle_chat(request: web.Request) -> web.Response:
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_chat(raw)
    if parsed is None:
        return error("input is required", 400)
    active = TURNS.start(session.id)
    if active is None:
        return error("Too many turns are running", 429, code="turns_full")
    try:
        async with lock(session.id):
            if active.cancel.is_set():
                return error(
                    "Turn interrupted by a newer message",
                    409,
                    err_type="turn_interrupted",
                    headers={"X-Session-Id": session.id},
                )
            if not await session.load():
                return error("Session not found", 404)
            apply_instructions(session, parsed.instructions)
            text = apply_turn_goal(session, parsed.input)
            if text is None:
                return error("/goal <task>", 400)
            if not await start_transcript(session, text):
                return error("Session could not be saved", 409)
            result, failure = await turn(session, active.cancel)
            if failure is not None:
                return failure
        return web.json_response(
            turn_body(session.id, result), headers={"X-Session-Id": session.id}
        )
    finally:
        TURNS.finish(active)


async def handle_chat_stream(request: web.Request) -> web.Response:
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_chat(raw)
    if parsed is None:
        return error("input is required", 400)
    active = TURNS.start(session.id)
    if active is None:
        return error("Too many turns are running", 429, code="turns_full")
    response = stream_response(request, {"X-Session-Id": session.id})
    await response.prepare(request)
    try:
        async with lock(session.id):
            if active.cancel.is_set():
                await response.write(
                    named(
                        "error",
                        {
                            "message": "Turn interrupted by a newer message",
                            "code": "turn_interrupted",
                        },
                    )
                )
                return response
            await session.load()
            apply_instructions(session, parsed.instructions)
            text = apply_turn_goal(session, parsed.input)
            if text is None:
                await response.write(named("error", {"message": "/goal <task>"}))
                return response
            if not await start_transcript(session, text):
                await response.write(named("error", {"message": "Session could not be saved"}))
                return response
            await _stream_turn(response, session, "assistant.delta", active.cancel)
        return response
    finally:
        TURNS.finish(active)


def _parse_chat(raw: dict) -> ChatInput | None:
    """Validate and parse a chat request body.

    Returns *None* when ``input`` is missing or empty (the error is
    emitted by the caller so we keep the existing error format).
    """
    if not isinstance(raw, dict):
        return None
    input_val = raw.get("input")
    if not isinstance(input_val, str) or not input_val.strip():
        return None
    return ChatInput.model_validate(
        {"input": input_val, "instructions": raw.get("instructions")},
        strict=False,
    )


async def _stream_turn(
    response: web.StreamResponse,
    session,
    delta_event: str,
    cancel,
) -> dict:
    result = None
    try:
        async with aclosing(events(session, cancel)) as stream:
            async for event in stream:
                kind = event["kind"]
                if kind == "reasoning" and event.get("text"):
                    await response.write(named("reasoning.delta", {"text": event["text"]}))
                elif kind == "token" and event.get("text"):
                    await response.write(named(delta_event, {"text": event["text"]}))
                elif kind == "tool" and event.get("phase") == "start":
                    await response.write(named("tool.started", tool_payload(event)))
                elif kind == "tool":
                    name = "tool.failed" if event.get("error") else "tool.completed"
                    await response.write(named(name, tool_payload(event)))
                elif kind == "done":
                    result = event["result"]
    except Exception as exc:
        logger.exception("chat stream failed session=%s", session.id)
        result = empty_result(session.id, error=str(exc))
    if result is None:
        result = empty_result(session.id, error="agent stream ended without a result")
    status = turn_status(result)
    terminal = {
        "completed": "run.completed",
        "incomplete": "run.completed",
        "failed": "run.failed",
        "cancelled": "run.cancelled",
    }[status]
    await response.write(named(terminal, turn_body(session.id, result)))
    return result
