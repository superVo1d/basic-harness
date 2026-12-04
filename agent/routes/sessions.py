"""Session CRUD and transcript routes."""

from __future__ import annotations

import asyncio
import uuid

from aiohttp import web

from agent import attachments as attachments_module
from agent import db
from agent import mcp as mcp_module
from agent.auth import current_user_id
from agent.http.common import ID_RE, LIVE_TRANSCRIPTS, as_bool, body, error, lock
from agent.repos import sessions as sessions_repo
from agent.routes.artifacts import (
    handle_download_artifact,
    handle_list_artifacts,
    handle_public_artifact,
)
from agent.routes.common import stored
from agent.routes.profiles import preview, stored_profile
from agent.routes.serializers import session_row, with_tool_titles
from agent.routes.validators import check_id
from agent.schemas.request import CreateSessionInput, ListSessionsQuery, PatchSessionInput
from agent.session import Session, delete_session, list_sessions
from agent.subagents import deleting_parent


def register(app: web.Application) -> None:
    app.router.add_get("/api/v1/sessions", handle_list_sessions)
    app.router.add_post("/api/v1/sessions", handle_create_session)
    app.router.add_get("/api/v1/sessions/{session_id}", handle_get_session)
    app.router.add_patch("/api/v1/sessions/{session_id}", handle_patch_session)
    app.router.add_delete("/api/v1/sessions/{session_id}", handle_delete_session)
    app.router.add_get("/api/v1/sessions/{session_id}/messages", handle_messages)
    app.router.add_post(
        "/api/v1/sessions/{session_id}/prompt/refresh", handle_refresh_prompt
    )
    app.router.add_post(
        "/api/v1/sessions/{session_id}/attachments",
        attachments_module.handle_attachments,
    )
    app.router.add_get(
        "/api/v1/sessions/{session_id}/attachments/{name}",
        attachments_module.handle_attachment_file,
    )
    app.router.add_get("/api/v1/sessions/{session_id}/artifacts", handle_list_artifacts)
    app.router.add_get(
        "/api/v1/sessions/{session_id}/artifacts/{artifact_id}", handle_download_artifact
    )
    app.router.add_get(
        "/artifacts/{session_id}/{artifact_id}/{filename}",
        handle_public_artifact,
    )
    app.router.add_post(
        "/api/v1/sessions/{session_id}/stop", handle_stop_session
    )


async def handle_list_sessions(request: web.Request) -> web.Response:
    try:
        parsed = ListSessionsQuery.model_validate(
            {
                "limit": request.query.get("limit", "50"),
                "offset": request.query.get("offset", "0"),
                "include_children": as_bool(request.query.get("include_children")),
            },
            strict=False,
        )
    except ValueError as exc:
        return error(str(exc), 400)
    include_children = parsed.include_children
    user_id = current_user_id.get()
    if db.configured() and user_id:
        rows = await sessions_repo.list_rows(
            user_id, include_children=include_children, limit=parsed.limit, offset=parsed.offset
        )
    else:
        rows = list_sessions(include_children=include_children)[
            parsed.offset: parsed.offset + parsed.limit
        ]
    return web.json_response({"object": "list", "data": rows})


async def handle_create_session(request: web.Request) -> web.Response:
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_create_session(raw)
    if parsed is None:
        return error("invalid request body", 400)
    session_id = parsed.id or uuid.uuid4().hex[:8]
    if not ID_RE.fullmatch(session_id):
        return error("Invalid session ID", 400)
    session = Session(_id=session_id)
    if await session.load():
        return error("Session already exists", 409, code="session_already_exists")
    if parsed.parent_id:
        _, failure = await stored(parsed.parent_id)
        if failure is not None:
            return failure
    profile = None
    if parsed.profile_id is not None:
        if (parsed.mcp is not None or parsed.parent_id or parsed.role != "main"
                or parsed.delegation_depth):
            return error("A profile launch requires a new main session with its own MCP selection", 400)
        if parsed.id is not None:
            return error("Profile sessions use a server-assigned ID", 400)
        profile, failure = await stored_profile(parsed.profile_id)
        if failure is not None:
            return failure
        missing = (await preview(profile, current_user_id.get()))["missing"]
        if any(missing.values()):
            return error("Profile resources are unavailable. Check its preview.", 409,
                         code="profile_resources_unavailable")
        session_id = uuid.uuid4().hex
    session = Session(
        _id=session_id,
        title=parsed.title or (profile or {}).get("name"),
        mcp=profile["mcp"] if profile is not None else parsed.mcp,
        profile=profile,
        parent_id=parsed.parent_id,
        role=parsed.role,
        delegation_depth=parsed.delegation_depth,
    )
    if not await session.save():
        return error("Session already exists", 409, code="session_already_exists")
    return web.json_response(session_row(session), status=201)


def _parse_create_session(raw: dict) -> CreateSessionInput | None:
    """Validate session-creation body.

    Returns *None* when the request is clearly not a session-creation
    request (e.g. not a dict) so the caller can emit a generic error.
    """
    if not isinstance(raw, dict):
        return None
    return CreateSessionInput.model_validate(raw, strict=False)


async def handle_get_session(request: web.Request) -> web.Response:
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    return web.json_response(session_row(session))


async def handle_patch_session(request: web.Request) -> web.Response:
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_patch_session(raw)
    if parsed is None or (parsed.title is None and parsed.mcp is None):
        return error("title or mcp is required", 400)
    # Opening a chat socket may reapply the session's MCP selection. An
    # unchanged selection can be confirmed while inference owns the turn lock.
    if (
        parsed.title is None
        and parsed.mcp == session.mcp
        and session.profile is None
    ):
        return web.json_response(session_row(session))
    async with lock(session.id):
        if not await session.load():
            return error("Session not found", 404, code="session_not_found")
        if parsed.title is not None:
            session.title = parsed.title
        if parsed.mcp is not None:
            if session.profile is not None:
                return error("MCP selection is fixed by the session profile", 409)
            session.mcp = parsed.mcp
            await asyncio.to_thread(mcp_module.close_session, session.id)
        await session.save()
    return web.json_response(session_row(session))


def _parse_patch_session(raw: dict) -> PatchSessionInput | None:
    """Validate session-patch body."""
    if not isinstance(raw, dict):
        return None
    return PatchSessionInput.model_validate(raw, strict=False)


async def handle_delete_session(request: web.Request) -> web.Response:
    session_id, failure = check_id(request.match_info["session_id"])
    if failure is not None:
        return failure
    async with lock(session_id):
        user_id = current_user_id.get()
        with deleting_parent(user_id, session_id) as allowed:
            if not allowed:
                return error("Session has active subagents", 409, code="subagents_active")
            if db.configured() and user_id:
                deleted = await sessions_repo.delete(session_id, user_id)
            else:
                deleted = delete_session(session_id)
    if not deleted:
        return error("Session not found", 404, code="session_not_found")
    return web.json_response({"id": session_id, "deleted": True})


async def handle_messages(request: web.Request) -> web.Response:
    key = (current_user_id.get(), request.match_info["session_id"])
    live = LIVE_TRANSCRIPTS.get(key)
    session, failure = await stored(key[1])
    if failure is not None:
        return failure
    session = LIVE_TRANSCRIPTS.get(key) or live or session
    folded = as_bool(request.query.get("include_compacted"))
    rows = session.history if folded else session.history[session.summary_upto:]
    payload = {"object": "list", "data": with_tool_titles(session.id, rows)}
    if folded and session.summary:
        payload["summary"] = session.summary
    return web.json_response(payload)


async def handle_refresh_prompt(request: web.Request) -> web.Response:
    """Rebuild the system prompt from current skills and instructions."""
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    session.refresh_prompt()
    return web.json_response({"session_id": session.id, "refreshed": True})


async def handle_stop_session(request: web.Request) -> web.Response:
    """Cancel the active turn for a session."""
    from agent.turns import TURNS
    session_id, failure = check_id(request.match_info["session_id"])
    if failure is not None:
        return failure
    _, failure = await stored(session_id)
    if failure is not None:
        return failure
    if TURNS.interrupt(session_id):
        return web.json_response({"session_id": session_id, "status": "cancelling"},
                                 status=202)
    return web.json_response({"session_id": session_id, "status": "idle"}, status=200)
