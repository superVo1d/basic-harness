"""WebSocket turn route."""

from __future__ import annotations

from contextlib import aclosing, contextmanager
import asyncio
import json
import logging
import threading

from aiohttp import web

from agent.clarify import bind_asker
from agent.goal import apply_turn_goal
from agent.http.common import events, lock
from agent.mcp_oauth import bind as bind_oauth
from agent.mcp_oauth import deliver as deliver_oauth
from agent.mcp_oauth import wait as wait_oauth
from agent.routes.common import apply_instructions, start_transcript, stored
from agent.routes.serializers import empty_result, tool_payload, turn_body, turn_status
from agent.routes.runs import (
    RUNS,
    _cancel_pending,
    enqueue,
    pause_queue,
    queue_snapshot,
    resume_queue,
)
from agent.schemas.request import (
    QueuedInput,
    WsClarifyMessage,
    WsMessage,
    WsOauthMessage,
    WsStopMessage,
    WsTurnMessage,
)
from agent.turns import TURNS


logger = logging.getLogger(__name__)

CLARIFY: dict[str, tuple[threading.Event, dict]] = {}
LIVE: dict[tuple[str | None, str], "Live"] = {}


class Live:
    """One running turn, shared by every socket attached right now."""

    def __init__(self) -> None:
        self.sockets: set = set()
        self.events: list[tuple[str, dict]] = []
        self.start: dict | None = None
        self.sequence = 0
        self.lock = asyncio.Lock()
        self.cancel: threading.Event | None = None
        self.task: asyncio.Task | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.generation = 0


def register(app: web.Application) -> None:
    app.router.add_get("/api/v1/sessions/{session_id}/ws", handle_session_ws)


async def handle_session_ws(request: web.Request) -> web.StreamResponse:
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    socket = web.WebSocketResponse(heartbeat=20)
    await socket.prepare(request)
    live = LIVE.setdefault((session.user_id, session.id), Live())
    live.loop = asyncio.get_running_loop()
    async with live.lock:
        if live.start is not None:
            await _ws_send(socket, "turn.started", live.start)
        for event, data in live.events:
            await _ws_send(socket, event, data)
        live.sockets.add(socket)
    await _ws_send(socket, "queue.updated", queue_snapshot(request.app, session))
    logger.info("ws handler: entering message loop for session %s", session.id)
    try:
        async for message in socket:
            logger.info("ws handler: received message type=%s", message.type)
            if message.type != web.WSMsgType.TEXT:
                if message.type in (web.WSMsgType.CLOSE, web.WSMsgType.CLOSING, web.WSMsgType.ERROR):
                    break
                continue
            try:
                raw = json.loads(message.data)
            except ValueError:
                raw = None
            if isinstance(raw, dict) and str(raw.get("type", "")).startswith("queue."):
                await _queue_command(request.app, session, live, socket, raw)
                continue
            payload, kind = _ws_body(message.data)
            if payload is None:
                await _ws_send(socket, "error", {"message": kind or "invalid json"})
                continue
            if kind == "clarify":
                assert isinstance(payload, WsClarifyMessage)
                _release_clarify(session.id, payload.reply)
                continue
            if kind == "stop":
                assert isinstance(payload, WsStopMessage)
                pause_queue(request.app, session)
                _stop_live(live, session.id)
                await _publish_live(
                    live, "queue.updated", queue_snapshot(request.app, session), remember=False,
                )
                continue
            if kind == "oauth":
                assert isinstance(payload, WsOauthMessage)
                _deliver_oauth(session.id, payload)
                continue
            if kind != "turn":
                await _ws_send(socket, "error", {"message": "expected type turn, stop, or oauth"})
                continue
            assert isinstance(payload, WsTurnMessage)
            await _start_turn(live, session, payload.input, payload)
    finally:
        await socket.close() if not socket.closed else None
        async with live.lock:
            live.sockets.discard(socket)
    return socket


async def _queue_command(app, session, live, socket, raw: dict) -> None:
    kind = raw["type"]
    try:
        if kind == "queue.add":
            enqueue(app, session, QueuedInput.model_validate(raw))
        elif kind == "queue.cancel":
            run_id = raw.get("run_id")
            run = RUNS.get(run_id) if isinstance(run_id, str) else None
            if (run is None or run.owner != session.user_id
                    or run.session_id != session.id or not await _cancel_pending(run)):
                raise ValueError("Run is no longer queued")
        elif kind == "queue.start":
            run_id = raw.get("run_id")
            run = RUNS.get(run_id) if isinstance(run_id, str) else None
            if (run is None or run.owner != session.user_id
                    or run.session_id != session.id or run.queue is None):
                raise ValueError("Run is no longer queued")
            queue = run.queue
            entry = next((item for item in queue.pending if item[0] is run), None)
            if entry is None:
                raise ValueError("Run is no longer queued")
            queue.pending.remove(entry)
            queue.pending.appendleft(entry)
            pause_queue(app, session)
            _stop_live(live, session.id)
            resume_queue(app, session)
        elif kind == "queue.resume":
            resume_queue(app, session)
        else:
            raise ValueError("Unknown queue command")
    except (ValueError, web.HTTPTooManyRequests) as exc:
        await _ws_send(socket, "queue.error", {"message": str(exc)})
    await _publish_live(live, "queue.updated", queue_snapshot(app, session), remember=False)


def _ws_body(raw: str):
    """Parse and validate a WebSocket message string.

    Returns ``(parsed, kind)`` on success or ``(None, error_message)`` on
    failure so the caller can emit an error event.
    """
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None, "invalid json"
    if not isinstance(payload, dict):
        return None, "invalid json"
    kind = payload.get("type", "turn")
    try:
        msg: WsMessage
        if kind == "turn":
            msg = WsTurnMessage.model_validate(payload, strict=False)
        elif kind == "clarify":
            msg = WsClarifyMessage.model_validate(payload, strict=False)
        elif kind == "stop":
            msg = WsStopMessage.model_validate(payload, strict=False)
        elif kind == "oauth":
            msg = WsOauthMessage.model_validate(payload, strict=False)
        else:
            return None, f"unknown message type: {kind}"
        return msg, kind
    except ValueError:
        return None, "invalid message format"


async def _ws_send(socket: web.WebSocketResponse, event: str, data: dict) -> None:
    if not socket.closed:
        try:
            await socket.send_json({"event": event, "data": data})
        except ConnectionResetError:
            pass


def _stop_live(live: Live, session_id: str) -> None:
    live.generation += 1
    if live.cancel is not None:
        live.cancel.set()
    _release_clarify(session_id, {"answers": {}, "outcome": "cancelled"})


def _deliver_oauth(session_id: str, payload: WsOauthMessage) -> None:
    deliver_oauth(
        session_id,
        payload.state,
        payload.code,
        payload.error,
    )


async def _start_turn(
    live: Live, session, text: str, payload: WsTurnMessage,
) -> None:
    previous = live.task
    active = TURNS.start(session.id)
    if active is None:
        await _publish_live(
            live, "error",
            {"message": "Too many turns are running", "code": "turns_full"},
            remember=False,
        )
        return
    live.generation += 1
    generation = live.generation
    if previous is not None and not previous.done():
        if live.cancel is not None:
            live.cancel.set()
        _release_clarify(session.id, {"answers": {}, "outcome": "cancelled"})
    async with live.lock:
        live.events.clear()
    live.task = asyncio.create_task(
        _replace_ws_turn(session, text, payload, active, generation, live)
    )


async def _replace_ws_turn(
    session, text: str, payload: WsTurnMessage, active, generation: int,
    live: Live,
) -> None:
    try:
        if live.generation != generation:
            return
        live.cancel = active.cancel
        await _ws_turn(session, text, payload, active.cancel, live)
    finally:
        TURNS.finish(active)
        if live.cancel is active.cancel:
            live.cancel = None


async def _ws_turn(
    session, text: str, payload: WsTurnMessage, cancel, live: Live,
) -> None:
    try:
        async with lock(session.id):
            if cancel.is_set():
                return
            if not await session.load():
                await _publish_live(live, "error", {"message": "Session not found"}, remember=False)
                return
            apply_instructions(session, payload.instructions)
            text = apply_turn_goal(session, text)
            if text is None:
                await _publish_live(live, "error", {"message": "/goal <task>"}, remember=False)
                return
            if not await start_transcript(session, text):
                await _publish_live(live, "error", {"message": "Session could not be saved"}, remember=False)
                return
            await _announce_turn(live, session, text)
            with chat_interactions(session.id, live, cancel):
                await _stream_socket(live, session, cancel)
    except Exception as exc:
        logger.exception("ws turn failed session=%s", session.id)
        await _publish_live(live, "error", {"message": str(exc)}, remember=True)


@contextmanager
def chat_interactions(session_id: str, live: Live, cancel: threading.Event):
    bind_asker(session_id, _socket_asker(session_id, cancel))
    bind_oauth(session_id, _socket_oauth(session_id, live, cancel))
    try:
        yield
    finally:
        bind_asker(session_id, None)
        bind_oauth(session_id, None)


async def _publish_live(
    live: Live, event: str, data: dict, *, remember: bool, fresh: bool = False
) -> None:
    async with live.lock:
        if fresh:
            live.events.clear()
        if live.start is not None and event.startswith("context."):
            live.start = {
                **live.start,
                "compaction": (
                    "running" if event == "context.compacting"
                    else "completed" if data.get("success") else "failed"
                ),
            }
        if not event.startswith("queue."):
            live.sequence += 1
            data = {**data, "event_id": live.sequence}
        if remember and not event.startswith("context."):
            live.events.append((event, data))
        sockets = list(live.sockets)
    for socket in sockets:
        await _ws_send(socket, event, data)


async def _announce_turn(live: Live, session, text: str, **extra) -> None:
    data = {
        "input": text,
        "user_index": sum(row.get("role") == "user" for row in session.history),
        **extra,
    }
    async with live.lock:
        live.events.clear()
        live.start = data
    await _publish_live(live, "turn.started", data, remember=False)


def _socket_asker(session_id: str, cancel: threading.Event):
    def ask(questions):
        event = threading.Event()
        box: dict = {}
        CLARIFY[session_id] = (event, box)
        try:
            while not event.wait(0.25):
                if cancel.is_set():
                    return {"answers": {}, "outcome": "cancelled"}
            reply = box.get("reply")
            if not isinstance(reply, dict):
                return {"answers": {}, "outcome": "cancelled"}
            return reply
        finally:
            current = CLARIFY.get(session_id)
            if current is not None and current[0] is event:
                CLARIFY.pop(session_id, None)

    return ask


def _socket_oauth(session_id: str, live: Live, cancel: threading.Event):
    def ask(server: str, authorization_url: str, state: str) -> str | None:
        loop = live.loop
        if loop is None:
            return None
        future = asyncio.run_coroutine_threadsafe(
            _publish_live(
                live,
                "oauth",
                {"server": server, "authorization_url": authorization_url, "state": state},
                remember=False,
            ),
            loop,
        )
        try:
            future.result(timeout=5)
        except Exception:
            logger.warning(
                "oauth event was not sent session=%s server=%s", session_id, server)
            return None
        return wait_oauth(session_id, state, cancel)

    return ask


def _release_clarify(session_id: str, reply: dict) -> None:
    slot = CLARIFY.get(session_id)
    if slot is None:
        return
    slot[1]["reply"] = reply
    slot[0].set()


async def _stream_socket(live: Live, session, cancel) -> None:
    result = None
    round_text = ""
    round_reason = ""
    try:
        async with aclosing(events(session, cancel)) as stream:
            async for event in stream:
                kind = event["kind"]
                if kind == "reasoning" and event.get("text"):
                    round_reason += event["text"]
                    await _publish_live(live, "reasoning.delta", {"text": event["text"]}, remember=True)
                elif kind == "token" and event.get("text"):
                    round_text += event["text"]
                    await _publish_live(live, "assistant.delta", {"text": event["text"]}, remember=True)
                elif kind == "tool" and event.get("phase") == "start":
                    round_text = ""
                    round_reason = ""
                    await _publish_live(live, "tool.started", _ws_tool(event), remember=True, fresh=True)
                elif kind == "tool":
                    round_text = ""
                    round_reason = ""
                    name = "tool.failed" if event.get("error") else "tool.completed"
                    await _publish_live(live, name, _ws_tool(event), remember=False, fresh=True)
                elif kind == "pause":
                    await _publish_live(live, "pause", {}, remember=False)
                elif kind == "subagent_started":
                    await _publish_live(live, "subagent.started", event, remember=True)
                elif kind in ("context_compacting", "context_compacted"):
                    await _publish_live(
                        live, kind.replace("_", "."), {"success": event.get("success")},
                        remember=True,
                    )
                elif kind == "done":
                    round_text = ""
                    round_reason = ""
                    result = event["result"]
                    async with live.lock:
                        live.events.clear()
    except asyncio.CancelledError:
        await _save_partial(session, round_text, round_reason)
        raise
    except Exception as exc:
        logger.exception("ws stream failed session=%s", session.id)
        await _save_partial(session, round_text, round_reason)
        result = empty_result(session.id, error=str(exc))
    else:
        await _save_partial(session, round_text, round_reason)
    if result is None:
        result = empty_result(session.id, error="agent stream ended without a result")
    status = turn_status(result)
    terminal = {
        "completed": "run.completed",
        "incomplete": "run.completed",
        "failed": "run.failed",
        "cancelled": "run.cancelled",
    }[status]
    # Remember the terminal event: a client that reconnects right after the run
    # ends must still learn how it ended. The next turn clears the buffer.
    await _publish_live(live, terminal, turn_body(session.id, result), remember=True, fresh=True)


def _keep_partial(session, content: str, reasoning: str) -> None:
    if not content and not reasoning:
        return
    if _tail_saved(session, content, reasoning):
        return
    message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    session.add(message)


def _tail_saved(session, content: str, reasoning: str) -> bool:
    for message in reversed(session.history):
        if message.get("role") == "tool":
            continue
        if message.get("role") != "assistant":
            return False
        saved = message.get("content") or ""
        thought = message.get("reasoning_content") or ""
        return saved == content and thought == reasoning
    return False


def _ws_tool(event: dict) -> dict:
    payload = tool_payload(event)
    arguments = event.get("arguments") or ""
    if arguments:
        payload["arguments"] = arguments if len(
            arguments) <= 4000 else arguments[:4000] + "…"
    result = event.get("result") or ""
    if result:
        payload["result"] = result if len(result) <= 4000 else result[:4000] + "…"
    return payload


async def _save_partial(session, content: str, reasoning: str) -> None:
    """Incremental save for partial assistant text in DB mode."""
    if not content and not reasoning:
        return
    if _tail_saved(session, content, reasoning):
        return
    message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    session.add(message)
    await session.save()
