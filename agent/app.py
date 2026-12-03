"""Application factory."""

from __future__ import annotations

import asyncio
import logging

from aiohttp import web
from pydantic import ValidationError

from agent import db, sandbox, syncdb
from agent.auth import authenticate
from agent.http.common import CORS, error
from agent.repos import users
from agent.routes import register


logger = logging.getLogger(__name__)


def create_app() -> web.Application:
    """Creates application with lifesycle callbacks."""
    app = web.Application(middlewares=[cors, authenticate])
    register(app)
    app.on_startup.append(_startup)
    app.on_cleanup.append(_cleanup)
    return app


@web.middleware
async def cors(request: web.Request, handler):
    """Middleware for handling cors."""
    if request.method == "OPTIONS":
        return web.Response(status=204, headers=CORS)
    try:
        response = await handler(request)
    except ValidationError as exc:
        issue = exc.errors(include_input=False)[0]
        field = ".".join(map(str, issue["loc"]))
        return error(f"{field}: {issue['msg']}", 400, code="validation_error")
    if not response.prepared:
        response.headers.update(CORS)
    return response


async def _startup(app: web.Application) -> None:
    """Warms sandboxs, creates default user if doesn't exists."""
    # Warm the sandbox probe once so /ready and the first turn do not pay for it.
    try:
        backend = await asyncio.to_thread(sandbox.backend)
    except Exception:
        backend = ""
    app["sandbox_backend"] = backend or "none"
    logger.info("code execution sandbox: %s", app["sandbox_backend"])
    if not db.configured():
        logger.info("DATABASE_URL is empty; running in file mode")
        return
    await db.migrate()
    await asyncio.to_thread(syncdb.open_pool)
    user, generated = await users.ensure_default_user()
    app["default_user_id"] = user.id
    if generated:
        logger.warning("default user key was generated; store it now")


async def _cleanup(app: web.Application) -> None:
    await db.close_pool()
    syncdb.close_pool()
