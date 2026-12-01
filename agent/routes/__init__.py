"""Route registration."""

from __future__ import annotations

from aiohttp import web

from agent.routes import (
    chat,
    health,
    profiles,
    responses,
    runs,
    sessions,
    skills,
    subagents,
    users,
    ws,
)


def register(app: web.Application) -> None:
    """"Register application routes."""
    health.register(app)
    profiles.register(app)
    sessions.register(app)
    chat.register(app)
    ws.register(app)
    runs.register(app)
    responses.register(app)
    users.register(app)
    skills.register(app)
    subagents.register(app)
