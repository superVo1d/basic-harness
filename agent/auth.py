"""Bearer authentication for the multi-user mode.

With ``DATABASE_URL`` set, every API request must carry an opaque key unless
``ALLOW_ANONYMOUS`` is enabled. The key resolves to a user and that user is
attached to the request as ``request["user"]``. File mode keeps the old local
behaviour and never touches the database.
"""

from __future__ import annotations

from contextvars import ContextVar
import logging

from aiohttp import web

from agent import db
from agent.config import Settings
from agent.http.common import error
from agent.repos import users


logger = logging.getLogger(__name__)

PUBLIC_PATHS = frozenset({"/health", "/healthz", "/ready"})

# The authenticated user for the current request. Background tasks inherit the
# context, so a Session created while handling a request knows its owner.
current_user_id: ContextVar[str | None] = ContextVar("current_user_id", default=None)


def _is_public(path: str) -> bool:
    """Health probes and capability artifact links do not use the API key."""
    return path in PUBLIC_PATHS or path.startswith("/artifacts/")


def bearer(request: web.Request) -> str:
    header = request.headers.get("Authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer":
        return ""
    return value.strip()


@web.middleware
async def authenticate(request: web.Request, handler):
    if not db.configured():
        request["user"] = None
        return await handler(request)
    if _is_public(request.path):
        return await handler(request)
    settings = Settings()
    user = await users.authenticate(bearer(request))
    if user is None and settings.allow_anonymous:
        user = await users.default_user()
    if user is None:
        return error(
            "unauthorized",
            401,
            err_type="authentication_error",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request["user"] = user
    token = current_user_id.set(user.id)
    try:
        return await handler(request)
    finally:
        current_user_id.reset(token)


def current_user(request: web.Request):
    """The authenticated user, or None in file mode."""
    return request.get("user")
