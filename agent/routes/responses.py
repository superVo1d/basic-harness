"""OpenAI Responses-shaped routes."""

from __future__ import annotations

from contextlib import aclosing
import uuid

from aiohttp import web

from agent.goal import apply_turn_goal
from agent.http.common import ID_RE, body, error, events, lock, named, stream_response
from agent.routes.common import (
    apply_instructions,
    can_open,
    start_transcript,
    delete_response,
    read_response,
    stored,
    turn,
    write_response,
)
from agent.routes.serializers import (
    empty_result,
    new_response_id,
    response_record,
)
from agent.routes.validators import history, input_text, last_text
from agent.schemas.request import ResponseInput
from agent.session import Session
from agent.turns import TURNS


def register(app: web.Application) -> None:
    app.router.add_post("/api/v1/responses", handle_responses)
    app.router.add_get("/api/v1/responses/{response_id}", handle_get_response)
    app.router.add_delete("/api/v1/responses/{response_id}", handle_delete_response)


async def handle_responses(request: web.Request) -> web.Response:
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_response(raw)
    if parsed is None:
        return error("input is required", 400)
    prepared, failure = await _prepare_response(request, parsed)
    if failure is not None:
        return failure
    session, text, rows = prepared
    if not await can_open(session.id):
        return error("Session not found", 404, code="session_not_found")
    model = parsed.model or "agent"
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
            await session.load()
            if rows is not None:
                session.history = rows
                session.summary = None
                session.summary_upto = 0
            apply_instructions(session, parsed.instructions)
            text = apply_turn_goal(session, text)
            if text is None:
                return error("/goal <task>", 400)
            if not await start_transcript(session, text):
                return error("Session could not be saved", 409)
            if parsed.stream:
                response = stream_response(request, {"X-Session-Id": session.id})
                await response.prepare(request)
                response_id = new_response_id()
                await response.write(
                    named(
                        "response.created",
                        {"id": response_id, "object": "response", "status": "in_progress"},
                    )
                )
                result = None
                try:
                    async with aclosing(events(session, active.cancel)) as stream:
                        async for event in stream:
                            kind = event["kind"]
                            if kind == "reasoning" and event.get("text"):
                                await response.write(
                                    named("response.reasoning.delta",
                                          {"delta": event["text"]})
                                )
                            elif kind == "token" and event.get("text"):
                                await response.write(
                                    named("response.output_text.delta",
                                          {"delta": event["text"]})
                                )
                            elif kind == "tool" and event.get("phase") == "start":
                                await response.write(
                                    named(
                                        "response.output_item.added",
                                        {
                                            "item": {
                                                "type": "function_call",
                                                "status": "in_progress",
                                                "name": event.get("name") or "",
                                                "arguments": event.get("arguments") or "",
                                            }
                                        },
                                    )
                                )
                            elif kind == "tool":
                                await response.write(
                                    named(
                                        "response.output_item.done",
                                        {
                                            "item": {
                                                "type": "function_call_output",
                                                "status": "completed",
                                                "output": event.get("result") or "",
                                            }
                                        },
                                    )
                                )
                            elif kind == "done":
                                result = event["result"]
                except Exception as exc:
                    result = empty_result(session.id, error=str(exc))
                if result is None:
                    result = empty_result(
                        session.id, error="agent stream ended without a result")
                record = response_record(
                    session, result, model, parsed.previous_response_id, response_id=response_id)
                if parsed.store:
                    write_response(record)
                await response.write(named("response.completed", record))
                return response
            result, failure = await turn(session, active.cancel)
            if failure is not None:
                return failure
        record = response_record(session, result, model, parsed.previous_response_id)
        if parsed.store:
            write_response(record)
        return web.json_response(record, headers={"X-Session-Id": session.id})
    finally:
        TURNS.finish(active)


def _parse_response(raw: dict) -> ResponseInput | None:
    """Validate and parse a response request body.

    Returns *None* when the body is not a dict or ``input`` is missing.
    """
    if not isinstance(raw, dict):
        return None
    if "input" not in raw:
        return None
    return ResponseInput.model_validate(raw, strict=False)


async def handle_get_response(request: web.Request) -> web.Response:
    record = read_response(request.match_info["response_id"])
    if record is None:
        return error("Response not found", 404, code="response_not_found")
    return web.json_response(record)


async def handle_delete_response(request: web.Response) -> web.Response:
    response_id = request.match_info["response_id"]
    if not delete_response(response_id):
        return error("Response not found", 404, code="response_not_found")
    return web.json_response({"id": response_id, "object": "response", "deleted": True})


async def _prepare_response(request, parsed: ResponseInput):
    """Return (session, user text, optional replacement history)."""
    raw = parsed.input
    previous = parsed.previous_response_id
    if previous is not None:
        if not isinstance(previous, str) or not previous.startswith("resp_"):
            return None, error("Invalid previous_response_id", 400)
        record = read_response(previous)
        if record is None:
            return None, error("Response not found", 404, code="response_not_found")
        session, failure = await stored(record["session_id"])
        if failure is not None:
            return None, failure
        text, failure = input_text(last_text(raw) if isinstance(raw, list) else raw)
        if failure is not None:
            return None, failure
        return (session, text, None), None
    header = request.headers.get("X-Session-Id", "").strip()
    if isinstance(raw, list):
        rows, failure = history(raw)
        if failure is not None:
            return None, failure
        if not rows or rows[-1].get("role") != "user":
            return None, error("Last input message must be from the user", 400)
        text = rows[-1].get("content") or ""
        if not str(text).strip():
            return None, error("No user message found in input", 400)
        session_id = header or uuid.uuid4().hex[:8]
        if ID_RE.fullmatch(session_id) is None:
            return None, error("Invalid session ID", 400)
        session = Session(_id=session_id)
        return (session, str(text), rows[:-1]), None
    text, failure = input_text(raw)
    if failure is not None:
        return None, failure
    if header:
        if ID_RE.fullmatch(header) is None:
            return None, error("Invalid session ID", 400)
        session = Session(_id=header)
        return (session, text, None), None
    session = Session()
    return (session, text, None), None
