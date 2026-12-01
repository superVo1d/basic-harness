"""Client access to delegated child sessions."""

from __future__ import annotations

import json

from aiohttp import web

from agent import db
from agent.http.common import LIVE_TRANSCRIPTS, body, error
from agent.repos import sessions as sessions_repo
from agent.routes.common import stored
from agent.routes.runs import RUNS
from agent.routes.serializers import with_tool_titles
from agent.session import Session, list_sessions
from agent.subagents import DelegationLimit, SubagentTask, spawn


def register(app: web.Application) -> None:
    path = "/api/v1/sessions/{session_id}/subagents"
    app.router.add_get(path, handle_list)
    app.router.add_post(path, handle_spawn)
    app.router.add_get(path + "/{child_id}/messages", handle_child_messages)


async def handle_child_messages(request: web.Request) -> web.Response:
    parent, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    child_id = request.match_info["child_id"]
    child, failure = await stored(child_id)
    if failure is not None:
        return failure
    if child.role != "subagent" or child.parent_id != parent.id:
        return error("Subagent not found", 404)
    child = LIVE_TRANSCRIPTS.get((child.user_id, child.id), child)
    run = next((run for run in RUNS.values()
                if run.owner == child.user_id and run.session_id == child.id), None)
    rows = with_tool_titles(child.id, child.history)
    if run is not None and run.status == "running":
        partial = _partial_reply(run.events, rows)
        if partial is not None:
            rows.append(partial)
    return web.json_response({
        "data": rows,
        "status": run.status if run is not None else _saved_status(parent.history, child.id),
    })


def _partial_reply(events: list[dict], rows: list[dict]) -> dict | None:
    content, reasoning = [], []
    for event in reversed(events):
        kind = event["event"]
        if kind.startswith("tool."):
            break
        if kind == "message.delta":
            content.append(event["data"]["text"])
        if kind == "reasoning.delta":
            reasoning.append(event["data"]["text"])
    text = "".join(reversed(content))
    thought = "".join(reversed(reasoning))
    if not text and not thought:
        return None
    last = rows[-1] if rows else {}
    if last.get("role") == "assistant" and (
        (last.get("content") or "") == text
        and (last.get("reasoning_content") or "") == thought
    ):
        return None
    return {"role": "assistant", "content": text, "reasoning_content": thought}


async def handle_spawn(request: web.Request) -> web.Response:
    parent, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    raw, failure = await body(request)
    if failure is not None:
        return failure
    prompt = SubagentTask.model_validate(raw)
    if parent.role != "main" or parent.delegation_depth:
        return error("Subagents cannot delegate", 409, code="delegation_depth")
    try:
        run, _ = await spawn(parent, prompt)
    except DelegationLimit as exc:
        return error(str(exc), 429, code="delegation_limit")
    return web.json_response({
        "parent_id": parent.id,
        "session_id": run.session_id,
        "run_id": run.id,
        "status": run.status,
    }, status=202, headers={"X-Session-Id": run.session_id})


async def handle_list(request: web.Request) -> web.Response:
    parent, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    try:
        limit = int(request.query.get("limit", "50"))
        offset = int(request.query.get("offset", "0"))
        if not 1 <= limit <= 200 or not 0 <= offset <= 100_000:
            raise ValueError
    except ValueError:
        return error("limit must be 1–200 and offset must be 0–100000", 400)
    if db.configured():
        rows = await sessions_repo.list_rows(
            parent.user_id, limit=limit, offset=offset, parent_id=parent.id,
        )
    else:
        rows = [
            row for row in list_sessions(include_children=True)
            if row["parent_id"] == parent.id and row["role"] == "subagent"
        ][offset:offset + limit]

    ids = {row["id"] for row in rows}
    runs = {
        run.session_id: run for run in RUNS.values()
        if run.owner == parent.user_id and run.session_id in ids
    }
    for row in rows:
        run = runs.get(row["id"])
        if run is not None:
            row.update(run_id=run.id, status=run.status)
            row["started_at"] = run.created
            row["finished_at"] = _run_finished_at(run)
            row["latest_activity"] = _latest_activity(run.events)
        else:
            row["status"] = _saved_status(parent.history, row["id"])
            row["started_at"] = row.get("created_at")
            row["finished_at"] = None
            row["latest_activity"] = None
        child = Session(_id=row["id"], user_id=parent.user_id)
        if await child.load():
            row["todo_plan"] = _last_todos(child.history)
        else:
            row["todo_plan"] = None
    return web.json_response({"object": "list", "data": rows})


def _last_todos(history: list[dict]) -> list[dict] | None:
    """Recover the last successful todo snapshot from a child's transcript."""
    result = None
    todo_calls = set()
    for row in history:
        if row.get("role") == "assistant":
            for call in row.get("tool_calls") or []:
                if call.get("function", {}).get("name") in ("todo_list", "todo_write"):
                    todo_calls.add(call.get("id"))
        if row.get("role") != "tool" or row.get("tool_call_id") not in todo_calls:
            continue
        try:
            data = json.loads(row.get("content") or "")
        except (TypeError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("todos"), list):
            result = data["todos"]
    return result


def _latest_activity(events: list[dict]) -> str | None:
    for event in reversed(events):
        if event.get("event") not in ("tool.started", "tool.completed"):
            continue
        data = event.get("data") or {}
        name = data.get("title") or data.get("tool")
        if isinstance(name, str) and name.strip():
            return name.strip()[:200]
    return None


def _saved_status(history: list[dict], child_id: str) -> str | None:
    for row in reversed(history):
        if row.get("role") != "tool":
            continue
        try:
            data = json.loads(row.get("content") or "")
        except (TypeError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        for result in data.get("results") or []:
            if isinstance(result, dict) and result.get("session_id") == child_id:
                return result.get("status")
    return None


def _run_finished_at(run) -> float | None:
    if run.status in ("started", "running"):
        return None
    for event in reversed(run.events):
        if event.get("event") in ("run.completed", "run.failed", "run.cancelled"):
            duration_ms = event.get("data", {}).get("duration_ms") or 0
            return run.created + max(0, duration_ms) / 1000
    return None
