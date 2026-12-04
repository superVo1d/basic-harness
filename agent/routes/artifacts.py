"""List and download files explicitly published by a session."""

import mimetypes
from pathlib import Path
from urllib.parse import quote

from aiohttp import web

from agent import artifacts
from agent.http.common import error
from agent.routes.common import stored
from agent.tools.files import image_mime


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


async def handle_public_artifact(request: web.Request) -> web.StreamResponse:
    """Serve a snapshot with no API key. The id and filename are the capability."""
    path = artifacts.find_public(
        request.match_info["session_id"],
        request.match_info["artifact_id"],
        request.match_info["filename"],
    )
    if path is None:
        return error("Artifact not found", 404, code="artifact_not_found")
    return _public_file(path)


def _public_file(path: Path) -> web.FileResponse:
    with path.open("rb") as handle:
        mime = image_mime(handle.read(16))
    quoted = quote(path.name, safe="")
    content_type = mime or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    # A published page has to render. Other types stay downloads.
    disposition = "inline" if mime or content_type == "text/html" else "attachment"
    return web.FileResponse(path, headers={
        "Content-Type": content_type,
        "Content-Disposition": f"{disposition}; filename*=UTF-8''{quoted}",
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, no-store",
    })
