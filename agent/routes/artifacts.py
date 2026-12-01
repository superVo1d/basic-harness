"""List and download files explicitly published by a session."""

from urllib.parse import quote

from aiohttp import web

from agent import artifacts
from agent.http.common import error
from agent.routes.common import stored


async def handle_list_artifacts(request: web.Request) -> web.Response:
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    rows = artifacts.listing(session.id, session.user_id)
    return web.json_response({"object": "list", "data": rows})


async def handle_download_artifact(request: web.Request) -> web.StreamResponse:
    session, failure = await stored(request.match_info["session_id"])
    if failure is not None:
        return failure
    path = artifacts.find(
        session.id, request.match_info["artifact_id"], session.user_id
    )
    if path is None:
        return error("Artifact not found", 404, code="artifact_not_found")
    return web.FileResponse(path, headers={
        "Content-Type": "application/octet-stream",
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(path.name, safe='')}",
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, no-store",
    })
