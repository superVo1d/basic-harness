"""Liveness and readiness probes."""

from __future__ import annotations

from aiohttp import web

from agent import db


def register(app: web.Application) -> None:
    app.router.add_get("/health", handle_health)
    app.router.add_get("/healthz", handle_health)
    app.router.add_get("/ready", handle_ready)


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok"})


async def handle_ready(request: web.Request) -> web.Response:
    sandbox = request.app.get("sandbox_backend", "none")
    if not db.configured():
        return web.json_response({"status": "ok", "database": "file", "sandbox": sandbox})
    if await db.health():
        return web.json_response({"status": "ok", "database": "ok", "sandbox": sandbox})
    return web.json_response(
        {"status": "unavailable", "database": "down", "sandbox": sandbox}, status=503
    )
