"""Personal session profiles and resource previews."""

from __future__ import annotations

import asyncio
import uuid

from aiohttp import web

from agent import mcp, skills
from agent.auth import current_user_id
from agent.http.common import body, error
from agent.repos import profiles
from agent.routes.validators import check_id
from agent.schemas.request import ProfileInput


def register(app: web.Application) -> None:
    path = "/api/v1/profiles"
    app.router.add_get(path, handle_list)
    app.router.add_post(path, handle_create)
    app.router.add_get(path + "/resources", handle_resources)
    app.router.add_get(path + "/{profile_id}", handle_get)
    app.router.add_put(path + "/{profile_id}", handle_update)
    app.router.add_delete(path + "/{profile_id}", handle_delete)
    app.router.add_get(path + "/{profile_id}/preview", handle_preview)


async def resources(user_id: str | None) -> dict:
    servers, catalog = await asyncio.gather(
        asyncio.to_thread(mcp.catalog, user_id),
        asyncio.to_thread(skills.profile_catalog, user_id),
    )
    return {"mcp": servers, "skills": catalog}


async def preview(config: dict, user_id: str | None) -> dict:
    available = await resources(user_id)
    known_mcp = {row["name"]: row for row in available["mcp"]}
    known_skills = {(row["name"], row["origin"]) for row in available["skills"]}
    return {
        "profile": config,
        "available": {
            "mcp": [known_mcp[name] for name in config["mcp"] if name in known_mcp],
            "skills": [
                row for row in available["skills"]
                if {"name": row["name"], "origin": row["origin"]} in config["skills"]
            ],
        },
        "missing": {
            "mcp": [name for name in config["mcp"] if name not in known_mcp],
            "skills": [
                ref for ref in config["skills"] if (ref["name"], ref["origin"]) not in known_skills
            ],
        },
    }


async def stored_profile(profile_id: str):
    profile_id, failure = check_id(profile_id)
    if failure is not None:
        return None, failure
    config = await profiles.get(current_user_id.get(), profile_id)
    if config is None:
        return None, error("Profile not found", 404, code="profile_not_found")
    return config, None


async def handle_list(request):
    rows = await profiles.list_rows(current_user_id.get())
    return web.json_response({"object": "list", "data": rows})


async def handle_resources(request):
    return web.json_response(await resources(current_user_id.get()))


async def handle_get(request):
    config, failure = await stored_profile(request.match_info["profile_id"])
    return failure if failure is not None else web.json_response(config)


async def handle_preview(request):
    config, failure = await stored_profile(request.match_info["profile_id"])
    if failure is not None:
        return failure
    return web.json_response(await preview(config, current_user_id.get()))


async def handle_create(request):
    return await _write(request, uuid.uuid4().hex, create=True)


async def handle_update(request):
    profile_id, failure = check_id(request.match_info["profile_id"])
    if failure is not None:
        return failure
    return await _write(request, profile_id, create=False)


async def _write(request, profile_id, *, create):
    raw, failure = await body(request)
    if failure is not None:
        return failure
    config = {"id": profile_id, **ProfileInput.model_validate(raw).model_dump()}
    if not await profiles.save(current_user_id.get(), config, create=create):
        return error("Profile not found", 404, code="profile_not_found")
    return web.json_response(config, status=201 if create else 200)


async def handle_delete(request):
    profile_id, failure = check_id(request.match_info["profile_id"])
    if failure is not None:
        return failure
    if not await profiles.delete(current_user_id.get(), profile_id):
        return error("Profile not found", 404, code="profile_not_found")
    return web.json_response({"id": profile_id, "deleted": True})
