"""Skill CRUD for the signed-in user.

The agent still manages skills through tools. This route is the thin gateway
for clients that want to list, read, create, edit, or delete the same files
without starting a turn. Shared skills are readable; writes always land in the
user's private tree, or in a session tree when ``scope=session`` is explicit.
"""

from __future__ import annotations

from aiohttp import web

from agent import skills as skills_module
from agent.auth import current_user_id
from agent.http.common import body, error
from agent.routes.common import stored
from agent.routes.validators import check_id
from agent.schemas.request import CreateSkillInput, PatchSkillInput, PromoteSkillInput


def register(app: web.Application) -> None:
    app.router.add_get("/api/v1/skills", handle_list_skills)
    app.router.add_post("/api/v1/skills", handle_create_skill)
    app.router.add_post("/api/v1/skills/{name:.*}/promote", handle_promote_skill)
    app.router.add_get("/api/v1/skills/{name:.*}", handle_get_skill)
    app.router.add_patch("/api/v1/skills/{name:.*}", handle_patch_skill)
    app.router.add_delete("/api/v1/skills/{name:.*}", handle_delete_skill)


def _user_id(request: web.Request) -> str | None:
    user = request.get("user")
    if user is not None:
        return getattr(user, "id", None)
    return current_user_id.get()


async def _session(request: web.Request, session_id, *, details=False):
    """Validate a session id and its ownership before writing session skills."""
    if session_id is None:
        return None, None
    if not isinstance(session_id, str) or not session_id.strip():
        return None, error("session_id must be a string", 400)
    session_id, failure = check_id(session_id.strip())
    if failure is not None:
        return None, failure
    session, failure = await stored(session_id)
    if failure is not None:
        return None, failure
    return (session if details else session_id), None


def _row(result: dict) -> dict:
    return {
        "name": result.get("name") or "",
        "origin": result.get("origin") or "",
        "path": result.get("path") or "",
        "category": result.get("category") or "",
        "overrides_shared": bool(result.get("overrides_shared")),
    }


async def handle_list_skills(request: web.Request) -> web.Response:
    category = request.query.get("category", "")
    session_id = request.query.get("session_id")
    session, failure = await _session(request, session_id, details=True)
    if failure is not None:
        return failure
    user_id = _user_id(request)
    session_id = session.id if session else None
    with skills_module.selected_skills(session.profile if session else None, session_id, user_id):
        rows = skills_module.list_skills(
            category=category or "", session_id=session_id, user_id=user_id,
        )
    return web.json_response({"object": "list", "data": rows})


async def handle_get_skill(request: web.Request) -> web.Response:
    name = request.match_info.get("name", "").strip()
    if not name:
        return error("skill name is required", 400)
    session_id = request.query.get("session_id")
    session, failure = await _session(request, session_id, details=True)
    if failure is not None:
        return failure
    user_id = _user_id(request)
    session_id = session.id if session else None
    with skills_module.selected_skills(session.profile if session else None, session_id, user_id):
        result = skills_module.read_skill(
            name, file_path=request.query.get("file_path", ""),
            session_id=session_id, user_id=user_id,
        )
    if result.get("error"):
        message = str(result["error"])
        status = 404 if "unknown skill" in message else 400
        return error(message, status)
    return web.json_response(result)


async def handle_create_skill(request: web.Request) -> web.Response:
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_create_skill(raw)
    if parsed is None:
        return error("name and content are required", 400)
    session_id, failure = await _session(request, parsed.session_id)
    if failure is not None:
        return failure
    if parsed.scope == "session" and session_id is None:
        return error("session_id is required for session scope", 400)
    result = skills_module.manage_skill(
        "create",
        parsed.name,
        content=parsed.content,
        category=parsed.category,
        scope=parsed.scope,
        session_id=session_id,
        user_id=_user_id(request),
    )
    if result.get("error"):
        return error(str(result["error"]), 400)
    row = _row(result)
    return web.json_response(row, status=201)


def _parse_create_skill(raw: dict) -> CreateSkillInput | None:
    """Validate create-skill body."""
    if not isinstance(raw, dict):
        return None
    return CreateSkillInput.model_validate(raw, strict=False)


async def handle_patch_skill(request: web.Request) -> web.Response:
    name = request.match_info.get("name", "").strip()
    if not name:
        return error("skill name is required", 400)
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_patch_skill(raw)
    if parsed is None:
        return error("invalid request body", 400)
    session_id, failure = await _session(request, parsed.session_id)
    if failure is not None:
        return failure
    if parsed.scope == "session" and session_id is None:
        return error("session_id is required for session scope", 400)
    result = skills_module.manage_skill(
        "patch",
        name,
        content=parsed.content,
        file_path=parsed.file_path,
        old_string=parsed.old_string,
        new_string=parsed.new_string,
        scope=parsed.scope,
        session_id=session_id,
        user_id=_user_id(request),
    )
    if result.get("error"):
        return error(str(result["error"]), 400)
    return web.json_response(result)


def _parse_patch_skill(raw: dict) -> PatchSkillInput | None:
    """Validate patch-skill body."""
    if not isinstance(raw, dict):
        return None
    return PatchSkillInput.model_validate(raw, strict=False)


async def handle_delete_skill(request: web.Request) -> web.Response:
    name = request.match_info.get("name", "").strip()
    if not name:
        return error("skill name is required", 400)
    scope = request.query.get("scope", "")
    if scope not in ("", "user", "session"):
        return error("scope must be user or session", 400)
    session_id = request.query.get("session_id")
    session_id, failure = await _session(request, session_id)
    if failure is not None:
        return failure
    if scope == "session" and session_id is None:
        return error("session_id is required for session scope", 400)
    result = skills_module.manage_skill(
        "delete",
        name,
        scope=scope,
        session_id=session_id,
        user_id=_user_id(request),
    )
    if result.get("error"):
        return error(str(result["error"]), 400)
    return web.json_response(result)


async def handle_promote_skill(request: web.Request) -> web.Response:
    name = request.match_info.get("name", "").strip()
    if not name:
        return error("skill name is required", 400)
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_promote_skill(raw)
    if parsed is None:
        return error("session_id is required", 400)
    session_id, failure = await _session(request, parsed.session_id)
    if failure is not None:
        return failure
    if session_id is None:
        return error("session_id is required to promote a session skill", 400)
    result = skills_module.manage_skill(
        "promote",
        name,
        session_id=session_id,
        replace=parsed.replace,
        user_id=_user_id(request),
    )
    if result.get("error"):
        return error(str(result["error"]), 400)
    return web.json_response(result)


def _parse_promote_skill(raw: dict) -> PromoteSkillInput | None:
    """Validate promote-skill body."""
    if not isinstance(raw, dict):
        return None
    return PromoteSkillInput.model_validate(raw, strict=False)
