"""Client file attachments staged into the session workspace.

A client posts one ``multipart/form-data`` request and gets back ``@file:``
references to workspace-relative paths. Nothing about the caller's product leaks
in here: the harness only knows bytes, a session id, and its own workspace. The
agent then reads those paths with the tools it already has (``read_file`` for
documents, ``vision_analyze`` for pictures).
"""

from __future__ import annotations

import logging
import mimetypes
import os
import re
from pathlib import Path

from aiohttp import web

from agent import db
from agent.config import Settings
from agent.http.common import ID_RE as _ID_RE
from agent.workspace import workspace_path

logger = logging.getLogger(__name__)

settings = Settings()

UPLOADS_DIR = "attachments"
REF_PREFIX = "@file:"
_CHUNK_BYTES = 1024 * 1024
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_NAME_CHARS = 120
_MAX_NAME_ATTEMPTS = 1000
_AUTH_SCHEME = "Bearer "


class _TooLarge(Exception):
    """The part crossed ``attachment_max_bytes`` while streaming to disk."""


def _authorized(request: web.Request) -> bool:
    """Accept ``Authorization: Bearer <token>``. An unset token disables the check.

    With Postgres configured, the global API-key middleware has already
    authenticated the request, so the legacy single-token check is skipped.
    """
    if db.configured():
        return True
    token = settings.api_token
    if not token:
        return True
    return request.headers.get("Authorization", "") == f"{_AUTH_SCHEME}{token}"


def _safe_name(value: str) -> str:
    """A basename every workspace path can hold: no separators, no ``..``, bounded length."""
    name = Path(str(value or "attachment"))
    stem = _SAFE_NAME.sub("-", name.stem).strip(".-") or "attachment"
    suffix = _SAFE_NAME.sub("-", name.suffix).rstrip(".-")
    return stem[:_MAX_NAME_CHARS - len(suffix)] + suffix


def _open_unique(root: Path, name: str):
    """Create *name* directly under *root*, bumping a suffix on collision.

    ``O_EXCL`` (``"xb"``) so a planted or dangling symlink is never followed.
    """
    stem = Path(name).stem or "attachment"
    suffix = Path(name).suffix
    for attempt in range(1, _MAX_NAME_ATTEMPTS + 1):
        candidate = root / (name if attempt == 1 else f"{stem}-{attempt}{suffix}")
        try:
            if os.path.lexists(candidate):
                raise FileExistsError(candidate)
            return candidate, candidate.open("xb")
        except FileExistsError:
            continue
    raise OSError(f"no free name for {name}")


async def _drain(part) -> None:
    """Consume a part that will not be stored, so the reader reaches the next one."""
    while await part.read_chunk(_CHUNK_BYTES):
        pass


async def _save_part(part, root: Path) -> dict:
    """Stream one uploaded part to disk; the caller holds the size cap."""
    target, handle = _open_unique(root, _safe_name(part.filename))
    size = 0
    try:
        with handle:
            while True:
                chunk = await part.read_chunk(_CHUNK_BYTES)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.attachment_max_bytes:
                    raise _TooLarge
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    media_type = part.headers.get(
        "Content-Type") or mimetypes.guess_type(target.name)[0]
    return {
        "name": target.name,
        "path": (Path(UPLOADS_DIR) / target.name).as_posix(),
        "bytes": size,
        "media_type": media_type or "application/octet-stream",
    }


async def handle_attachments(request: web.Request) -> web.Response:
    """``POST /api/sessions/{session_id}/attachments`` — store a turn's files.

    Returns ``@file:`` refs for the client to put in the next turn's text.
    """
    if not _authorized(request):
        return _error("unauthorized", 401)
    session_id = request.match_info.get("session_id", "")
    if _ID_RE.fullmatch(session_id) is None:
        return _error("Invalid session ID", 400)
    if db.configured():
        from agent.routes.common import stored

        _, failure = await stored(session_id)
        if failure is not None:
            return failure
    if not (request.content_type or "").startswith("multipart/"):
        return _error("multipart/form-data required", 415)
    if request.content_length and request.content_length > _request_cap():
        return _error("request is too large", 413)

    root = workspace_path(session_id) / UPLOADS_DIR
    root.mkdir(mode=0o700, parents=True, exist_ok=True)

    saved: list[dict] = []
    overflow = False
    reader = await request.multipart()
    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name != "files" or not part.filename:
            continue
        if len(saved) >= settings.attachment_max_files:
            overflow = True
            await _drain(part)
            continue
        try:
            saved.append(await _save_part(part, root))
        except _TooLarge:
            return _error("file is too large", 413)
        except OSError as exc:
            logger.warning("attachment store failed session=%s: %s", session_id, exc)
            return _error("could not store the file", 500)

    if overflow:
        return _error(f"at most {settings.attachment_max_files} files per request", 400)
    if not saved:
        return _error("no files in the request", 400)
    logger.info("attachments stored session=%s count=%d", session_id, len(saved))
    return web.json_response({
        "attachments": saved,
        "refs": [f"{REF_PREFIX}{row['path']}" for row in saved],
    })


def _request_cap() -> int:
    """Whole-request ceiling: every file at the cap, plus multipart framing slack."""
    return settings.attachment_max_bytes * settings.attachment_max_files + 1024 * 1024


def _error(message: str, status: int) -> web.Response:
    return web.json_response(
        {"error": {"message": message, "type": "invalid_request_error"}},
        status=status,
    )
