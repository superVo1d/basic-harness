"""Background run routes."""

from __future__ import annotations

from collections import deque
from contextlib import aclosing
from dataclasses import dataclass, field
import asyncio
import logging
import threading
import time
import uuid

from aiohttp import web

from agent.config import Settings
from agent.goal import apply_turn_goal
from agent.http.common import ID_RE, body, error, events, lock, named, stream_response
from agent.routes.common import apply_instructions, can_open, start_transcript, stored
from agent.routes.serializers import (
    empty_result,
    response_usage,
    run_body,
    tool_payload,
    turn_status,
)
from agent.routes.validators import history
from agent.schemas.request import QueuedInput, RunInput
from agent.session import Session, _current_user_id
from agent.turns import TURNS, TurnCapacity


logger = logging.getLogger(__name__)

TERMINAL = frozenset({"completed", "failed", "cancelled", "incomplete"})
RUN_RETENTION_SECONDS = 900
RUN_EVENT_LIMIT = 1024
QUEUE_LIMIT = 32
RUNS: dict[str, "Run"] = {}


class Run:
    def __init__(self, run_id: str, session_id: str, model: str) -> None:
        self.id = run_id
        self.owner = _current_user_id()
        self.event_offset = 0
        self.session_id = session_id
        self.model = model
        self.created = int(time.time())
        self.status = "started"
        self.output = ""
        self.usage = {}
        self.error = None
        self.events: list[dict] = []
        self.cancel = threading.Event()
        self.queue: SessionQueue | None = None
        self.cond = asyncio.Condition()
        self.turn = None
        self.chat_app: web.Application | None = None


@dataclass
class SessionQueue:
    pending: deque[tuple[Run, QueuedInput]] = field(default_factory=deque)
    worker: asyncio.Task | None = None
    active: Run | None = None
    paused: bool = False


SESSION_QUEUES = web.AppKey("session_queues", dict)


def register(app: web.Application) -> None:
    """Register /runs API routes."""
    app[SESSION_QUEUES] = {}
    app.on_shutdown.append(_shutdown_queues)
    app.router.add_post("/api/v1/runs", handle_create_run)
    app.router.add_get("/api/v1/runs/{run_id}", handle_get_run)
    app.router.add_get("/api/v1/runs/{run_id}/events", handle_run_events)
    app.router.add_post("/api/v1/runs/{run_id}/stop", handle_stop_run)

    path = "/api/v1/sessions/{session_id}/queue"
    app.router.add_post(path, handle_enqueue)
    app.router.add_get(path, handle_list_queue)
    app.router.add_post(path + "/pause", handle_pause_queue)
    app.router.add_post(path + "/resume", handle_resume_queue)
    app.router.add_delete(path + "/{run_id}", handle_delete_queued)


async def handle_create_run(request: web.Request) -> web.Response:
    """Register /runs API routes."""
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_run(raw)
    if parsed is None:
        return error("input is required", 400)
    rows: list[dict] | None = None
    if parsed.conversation_history:
        rows, failure = history(parsed.conversation_history)
        if failure is not None:
            return failure
    session_id = parsed.session_id or uuid.uuid4().hex[:8]
    if not ID_RE.fullmatch(session_id):
        return error("Invalid session ID", 400)
    if not await can_open(session_id):
        return error("Session not found", 404, code="session_not_found")
    try:
        run, _ = start_run(session_id, parsed.input, rows, parsed.instructions)
    except TurnCapacity:
        return error("Too many turns are running", 429, code="turns_full")
    return _run_receipt(run)


def start_run(
    session_id: str,
    text: str,
    rows=None,
    instructions=None,
    *,
    existing=False,
    child=False,
):
    """Start a background turn for a session the caller is authorized to use."""
    run = _new_run(session_id)
    turn = TURNS.start(session_id, cancel=run.cancel, child=child)
    if turn is None:
        RUNS.pop(run.id, None)
        raise TurnCapacity()
    run.turn = turn
    task = asyncio.create_task(
        _execute_run(run, text, rows, instructions, existing=existing),
    )
    return run, task


def _new_run(session_id: str) -> Run:
    run = Run(f"run_{uuid.uuid4().hex[:24]}", session_id, Settings().agent_model)
    RUNS[run.id] = run
    return run


def _run_receipt(run: Run, **extra) -> web.Response:
    return web.json_response(
        {"run_id": run.id, "status": run.status, "session_id": run.session_id, **extra},
        status=202,
        headers={"X-Session-Id": run.session_id},
    )


async def handle_enqueue(request: web.Request) -> web.Response:
    raw, failure = await body(request)
    if failure is not None:
        return failure
    if raw.keys() - {"input", "instructions"}:
        return error("Queue accepts input and instructions", 400)
    parsed = QueuedInput.model_validate(raw)
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure

    try:
        run, position = enqueue(request.app, session, parsed)
    except web.HTTPTooManyRequests:
        return error("Session queue is full", 429, code="queue_full")
    return _run_receipt(run, position=position)


def enqueue(app, session, parsed: QueuedInput) -> tuple[Run, int]:
    queues = app[SESSION_QUEUES]
    key = (session.user_id, session.id)
    queue = queues.setdefault(key, SessionQueue())
    if len(queue.pending) >= QUEUE_LIMIT:
        raise web.HTTPTooManyRequests(text="Session queue is full")

    run = _new_run(session.id)
    run.status = "queued"
    run.queue = queue
    run.chat_app = app
    queue.pending.append((run, parsed))
    if queue.worker is None and not queue.paused:
        queue.worker = asyncio.create_task(_drain_queue(queues, key, queue))
    return run, len(queue.pending)


async def handle_list_queue(request: web.Request) -> web.Response:
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    return web.json_response(queue_snapshot(request.app, session))


def queue_snapshot(app, session) -> dict:
    queue = app[SESSION_QUEUES].get((session.user_id, session.id))
    return _queue_data(queue)


def _queue_data(queue: SessionQueue | None) -> dict:
    pending = queue.pending if queue is not None else ()
    return {
        "object": "list",
        "paused": queue.paused if queue is not None else False,
        "active": run_body(queue.active) if queue is not None and queue.active else None,
        "data": [
            {**run_body(run), "position": position, "input": prompt.input}
            for position, (run, prompt) in enumerate(pending, 1)
        ],
    }


async def handle_pause_queue(request: web.Request) -> web.Response:
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    pause_queue(request.app, session)
    return web.json_response({"paused": True})


def pause_queue(app, session) -> None:
    queue = app[SESSION_QUEUES].setdefault(
        (session.user_id, session.id), SessionQueue(),
    )
    queue.paused = True
    TURNS.interrupt(session.id)


async def handle_resume_queue(request: web.Request) -> web.Response:
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    resume_queue(request.app, session)
    return web.json_response({"paused": False})


def resume_queue(app, session) -> None:
    queues = app[SESSION_QUEUES]
    key = (session.user_id, session.id)
    queue = queues.get(key)
    if queue is not None:
        queue.paused = False
        if queue.worker is None:
            if queue.pending:
                queue.worker = asyncio.create_task(_drain_queue(queues, key, queue))
            else:
                queues.pop(key, None)


async def handle_delete_queued(request: web.Request) -> web.Response:
    run = RUNS.get(request.match_info["run_id"])
    if (run is None or run.owner != _current_user_id()
            or run.session_id != request.match_info["session_id"]):
        return error("Run not found", 404, code="run_not_found")
    if not await _cancel_pending(run):
        return error("Run is no longer queued", 409, code="run_not_queued")
    return web.json_response({"run_id": run.id, "status": "cancelled"})


async def _cancel_pending(run: Run) -> bool:
    queue = run.queue
    if queue is None:
        return False
    for entry in queue.pending:
        if entry[0] is run:
            queue.pending.remove(entry)
            break
    run.queue = None
    run.cancel.set()
    await _finish_run(run, empty_result(run.session_id, cancelled=True), None)
    return True


async def _drain_queue(queues: dict, key: tuple, queue: SessionQueue) -> None:
    try:
        while queue.pending and not queue.paused:
            waiting = None
            async with lock(key[1]):
                if not queue.pending or queue.paused:
                    break
                run, prompt = queue.pending[0]
                turn, claimed = TURNS.claim(run.session_id, run.cancel)
                if claimed:
                    queue.pending.popleft()
                    run.queue = None
                    run.turn = turn
                    queue.active = run
                    try:
                        await _execute_locked(
                            run, prompt.input, None, prompt.instructions, existing=True,
                        )
                    finally:
                        queue.active = None
                        await _chat_event(run, "queue.refresh", {})
                    continue
                waiting = turn
            if waiting is None:
                await TURNS.wait_for_room_async()
            else:
                await waiting.wait_async()
    finally:
        queue.worker = None
        if not queue.paused and not queue.pending:
            queues.pop(key, None)


async def _shutdown_queues(app: web.Application) -> None:
    queues = list(app[SESSION_QUEUES].values())
    for queue in queues:
        while queue.pending:
            await _cancel_pending(queue.pending[0][0])
        if queue.active is not None:
            queue.active.cancel.set()
        elif queue.worker is not None:
            queue.worker.cancel()
    await asyncio.gather(
        *(queue.worker for queue in queues if queue.worker is not None),
        return_exceptions=True,
    )


def _parse_run(raw: dict) -> RunInput | None:
    """Validate and parse a run request body.

    Returns *None* when ``input`` is missing or empty.
    """
    if not isinstance(raw, dict):
        return None
    input_val = raw.get("input")
    if not isinstance(input_val, str) or not input_val.strip():
        return None
    return RunInput.model_validate(
        {"input": input_val, **{k: v for k, v in raw.items() if k != "input"}},
        strict=False,
    )


async def handle_get_run(request: web.Request) -> web.Response:
    run = RUNS.get(request.match_info["run_id"])
    if run is None or run.owner != _current_user_id():
        return error("Run not found", 404, code="run_not_found")
    return web.json_response(run_body(run))


async def handle_run_events(request: web.Request) -> web.Response:
    run = RUNS.get(request.match_info["run_id"])
    if run is None or run.owner != _current_user_id():
        return error("Run not found", 404, code="run_not_found")
    response = stream_response(request, {"X-Session-Id": run.session_id})
    await response.prepare(request)
    cursor = 0
    while True:
        async with run.cond:
            while cursor >= run.event_offset + len(run.events) and run.status not in TERMINAL:
                await run.cond.wait()
            cursor = max(cursor, run.event_offset)
            fresh = list(run.events[cursor - run.event_offset:])
            done = run.status in TERMINAL
        for item in fresh:
            cursor += 1
            await response.write(named(item["event"], item["data"]))
        if done:
            break
    return response


async def handle_stop_run(request: web.Request) -> web.Response:
    run = RUNS.get(request.match_info["run_id"])
    if run is None or run.owner != _current_user_id():
        return error("Run not found", 404, code="run_not_found")
    if run.status in TERMINAL:
        return error("Run already finished", 409, code="run_finished")
    if await _cancel_pending(run):
        return web.json_response({"run_id": run.id, "status": "cancelled"}, status=202)
    run.cancel.set()
    return web.json_response({"run_id": run.id, "status": "cancelling"}, status=202)


async def _execute_run(run: Run, text: str, rows, instructions, *, existing=False) -> None:
    async with lock(run.session_id):
        await _execute_locked(run, text, rows, instructions, existing=existing)


async def _execute_locked(
    run: Run, text: str, rows, instructions, *, existing: bool = False,
) -> None:
    if run.cancel.is_set():
        await _finish_run(run, empty_result(run.session_id, cancelled=True), None)
        return
    async with run.cond:
        run.status = "running"
        run.cond.notify_all()
    try:
        session = Session(_id=run.session_id, user_id=run.owner)
        if not await session.load() and existing:
            raise RuntimeError("Session not found")
        if rows is not None:
            session.history = rows
            session.summary = None
            session.summary_upto = 0
        apply_instructions(session, instructions)
        text = apply_turn_goal(session, text)
        if text is None:
            await _finish_run(
                run, empty_result(run.session_id, error="/goal <task>"), "/goal <task>",
            )
            return
        if not await start_transcript(session, text):
            raise RuntimeError("Session could not be saved")
        if run.chat_app is not None:
            from agent.routes.ws import LIVE, Live, _announce_turn, chat_interactions

            live = LIVE.setdefault((run.owner, run.session_id), Live())
            await _announce_turn(live, session, text, run_id=run.id)
            with chat_interactions(session.id, live, run.cancel):
                result = await _stream_turn_to_run(run, session)
        else:
            result = await _stream_turn_to_run(run, session)
        await _finish_run(run, result, None)
    except Exception as exc:
        logger.exception("run failed id=%s", run.id)
        await _finish_run(run, empty_result(run.session_id, error=str(exc)), str(exc))


async def _stream_turn_to_run(run: Run, session: Session) -> dict:
    result = None
    async with aclosing(events(session, run.cancel)) as stream:
        async for event in stream:
            kind = event["kind"]
            if kind == "reasoning" and event.get("text"):
                await _publish(run, "reasoning.delta", {"text": event["text"]})
            elif kind == "token" and event.get("text"):
                await _publish(run, "message.delta", {"text": event["text"]})
            elif kind == "tool" and event.get("phase") == "start":
                await _publish(run, "tool.started", tool_payload(event))
            elif kind == "tool":
                name = "tool.failed" if event.get("error") else "tool.completed"
                await _publish(run, name, tool_payload(event))
            elif kind in ("context_compacting", "context_compacted"):
                await _publish(run, kind.replace("_", "."), {"success": event.get("success")})
            elif kind == "subagent_started":
                await _publish(run, "subagent.started", event)
            elif kind == "done":
                result = event["result"]
    if result is None:
        raise RuntimeError("agent stream ended without a result")
    return result


async def _publish(run: Run, event: str, data: dict) -> None:
    async with run.cond:
        if len(run.events) >= RUN_EVENT_LIMIT:
            run.events.pop(0)
            run.event_offset += 1
        run.events.append({"event": event, "data": data})
        run.cond.notify_all()
    await _chat_event(
        run, "assistant.delta" if event == "message.delta" else event, data,
        fresh=event.startswith("tool."),
    )


async def _chat_event(run: Run, event: str, data: dict, *, fresh: bool = False) -> None:
    if run.chat_app is None:
        return
    from agent.routes.ws import LIVE, _publish_live

    key = (run.owner, run.session_id)
    live = LIVE.get(key)
    if live is None:
        return
    if event == "queue.refresh":
        queue = run.chat_app[SESSION_QUEUES].get((run.owner, run.session_id))
        if queue is not None:
            await _publish_live(live, "queue.updated", _queue_data(queue), remember=False)
        return
    await _publish_live(
        live, event, {**data, "run_id": run.id},
        remember=event not in ("tool.completed", "tool.failed"), fresh=fresh,
    )


async def _finish_run(run: Run, result: dict, failure: str | None) -> None:
    was_active = run.turn is not None
    if run.turn is not None:
        TURNS.finish(run.turn)
        run.turn = None
    status = turn_status(result)
    payload = {
        "run_id": run.id,
        "session_id": run.session_id,
        "status": status,
        "output": result.get("final_response") or "",
        "usage": response_usage(result.get("usage") or {}),
        "duration_ms": int(result.get("duration_ms") or 0),
        "rounds": list(result.get("rounds") or []),
    }
    if failure or result.get("error"):
        payload["error"] = failure or result.get("error")
    event = {
        "completed": "run.completed",
        "incomplete": "run.completed",
        "failed": "run.failed",
        "cancelled": "run.cancelled",
    }[status]
    async with run.cond:
        run.output = payload["output"]
        run.usage = payload["usage"]
        run.error = payload.get("error")
        if len(run.events) >= RUN_EVENT_LIMIT:
            run.events.pop(0)
            run.event_offset += 1
        run.events.append({"event": event, "data": payload})
        run.status = status
        run.cond.notify_all()
    if was_active:
        await _chat_event(run, event, payload, fresh=True)

    asyncio.get_running_loop().call_later(RUN_RETENTION_SECONDS, RUNS.pop, run.id, None)
