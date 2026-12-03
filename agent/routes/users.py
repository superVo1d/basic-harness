"""User, API-key, and MCP-token administration.

MCP tokens are write-only: clients may set or delete one, but no endpoint
returns the clear text or the ciphertext.
"""

from __future__ import annotations

from aiohttp import web

from agent import db
from agent.auth import current_user_id
from agent.http.common import body, error
from agent.repos import mcp_servers, mcp_tokens, users
from agent.routes.validators import mcp_url
from agent.schemas.request import CreateMcptokenInput, CreateMcpsServerInput, CreateUserInput


def register(app: web.Application) -> None:
    app.router.add_get("/api/v1/users", handle_list_users)
    app.router.add_post("/api/v1/users", handle_create_user)
    app.router.add_get("/api/v1/users/{user_id}", handle_get_user)
    app.router.add_get("/api/v1/users/{user_id}/keys", handle_list_keys)
    app.router.add_post("/api/v1/users/{user_id}/keys", handle_issue_key)
    app.router.add_delete(
        "/api/v1/users/{user_id}/keys/{key_id}", handle_revoke_key
    )
    app.router.add_get(
        "/api/v1/users/{user_id}/mcp-tokens", handle_list_mcp_tokens
    )
    app.router.add_put(
        "/api/v1/users/{user_id}/mcp-tokens/{server}", handle_set_mcp_token
    )
    app.router.add_delete(
        "/api/v1/users/{user_id}/mcp-tokens/{server}", handle_delete_mcp_token
    )
    app.router.add_get(
        "/api/v1/users/{user_id}/mcp-servers", handle_list_mcp_servers
    )
    app.router.add_put(
        "/api/v1/users/{user_id}/mcp-servers/{name}", handle_set_mcp_server
    )
    app.router.add_delete(
        "/api/v1/users/{user_id}/mcp-servers/{name}", handle_delete_mcp_server
    )
    app.router.add_get("/api/v1/mcp-servers", handle_list_shared_mcp)
    app.router.add_put("/api/v1/mcp-servers/{name}", handle_set_shared_mcp)
    app.router.add_delete("/api/v1/mcp-servers/{name}", handle_delete_shared_mcp)


def _admin(request: web.Request) -> bool:
    user = request.get("user")
    return bool(user and user.role == "admin")


def _self(request: web.Request, user_id: str) -> bool:
    return current_user_id.get() == user_id


def _allowed(request: web.Request, user_id: str) -> bool:
    return _admin(request) or _self(request, user_id)


def _disabled() -> web.Response:
    return error("Postgres is not configured", 501, err_type="not_configured")


async def handle_list_users(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    if not _admin(request):
        return error("forbidden", 403, err_type="forbidden")
    rows = await users.list_users()
    return web.json_response({"object": "list", "data": [_user(row) for row in rows]})


async def handle_create_user(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    if not _admin(request):
        return error("forbidden", 403, err_type="forbidden")
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_create_user(raw)
    if parsed is None:
        return error("login is required", 400)
    existing = await users.get_user_by_login(parsed.login)
    if existing is not None:
        return error("User already exists", 409, code="user_exists")
    user = await users.create_user(
        parsed.login, str(parsed.display_name or ""), parsed.role
    )
    return web.json_response(_user(user), status=201)


def _parse_create_user(raw: dict) -> CreateUserInput | None:
    """Validate create-user body."""
    if not isinstance(raw, dict):
        return None
    return CreateUserInput.model_validate(raw, strict=False)


async def handle_get_user(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    user_id = request.match_info["user_id"]
    if not _allowed(request, user_id):
        return error("forbidden", 403, err_type="forbidden")
    user = await users.get_user(user_id)
    if user is None:
        return error("User not found", 404, code="user_not_found")
    return web.json_response(_user(user))


async def handle_list_keys(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    user_id = request.match_info["user_id"]
    if not _allowed(request, user_id):
        return error("forbidden", 403, err_type="forbidden")
    rows = await users.list_keys(user_id)
    return web.json_response(
        {
            "object": "list",
            "data": [
                {
                    "id": row.id,
                    "prefix": row.prefix,
                    "created_at": _iso(row.created_at),
                    "last_used_at": _iso(row.last_used_at),
                }
                for row in rows
            ],
        }
    )


async def handle_issue_key(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    user_id = request.match_info["user_id"]
    if not _allowed(request, user_id):
        return error("forbidden", 403, err_type="forbidden")
    if await users.get_user(user_id) is None:
        return error("User not found", 404, code="user_not_found")
    key = await users.issue_key(user_id)
    # The only time the clear key is returned. Store it now.
    return web.json_response({"key": key}, status=201)


async def handle_revoke_key(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    user_id = request.match_info["user_id"]
    if not _allowed(request, user_id):
        return error("forbidden", 403, err_type="forbidden")
    if not await users.revoke_key(request.match_info["key_id"]):
        return error("Key not found", 404, code="key_not_found")
    return web.json_response({"id": request.match_info["key_id"], "revoked": True})


async def handle_list_mcp_tokens(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    user_id = request.match_info["user_id"]
    if not _allowed(request, user_id):
        return error("forbidden", 403, err_type="forbidden")
    if await users.get_user(user_id) is None:
        return error("User not found", 404, code="user_not_found")
    servers = await mcp_tokens.list_servers(user_id)
    return web.json_response({"object": "list", "data": servers})


async def handle_set_mcp_token(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    user_id = request.match_info["user_id"]
    if not _allowed(request, user_id):
        return error("forbidden", 403, err_type="forbidden")
    if await users.get_user(user_id) is None:
        return error("User not found", 404, code="user_not_found")
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_mcp_token(raw)
    if parsed is None:
        return error("token is required", 400)
    server = request.match_info["server"]
    await mcp_tokens.save(user_id, server, parsed.token)
    return web.json_response({"server": server, "saved": True})


def _parse_mcp_token(raw: dict) -> CreateMcptokenInput | None:
    """Validate mcp-token body."""
    if not isinstance(raw, dict):
        return None
    return CreateMcptokenInput.model_validate(raw, strict=False)


async def handle_delete_mcp_token(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    user_id = request.match_info["user_id"]
    if not _allowed(request, user_id):
        return error("forbidden", 403, err_type="forbidden")
    server = request.match_info["server"]
    if not await mcp_tokens.delete(user_id, server):
        return error("Token not found", 404, code="token_not_found")
    return web.json_response({"server": server, "deleted": True})


async def handle_list_mcp_servers(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    user_id = request.match_info["user_id"]
    if not _allowed(request, user_id):
        return error("forbidden", 403, err_type="forbidden")
    if await users.get_user(user_id) is None:
        return error("User not found", 404, code="user_not_found")
    rows = await mcp_servers.list_servers(user_id)
    return web.json_response(
        {
            "object": "list",
            "data": [
                {"name": row.name, "url": row.url, "enabled": row.enabled}
                for row in rows
            ],
        }
    )


async def handle_set_mcp_server(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    user_id = request.match_info["user_id"]
    if not _allowed(request, user_id):
        return error("forbidden", 403, err_type="forbidden")
    if await users.get_user(user_id) is None:
        return error("User not found", 404, code="user_not_found")
    name = request.match_info["name"].strip()
    if not name:
        return error("name is required", 400)
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_mcp_server(raw)
    if parsed is None:
        return error("url is required", 400)
    url, failure = mcp_url(parsed.url)
    if failure is not None:
        return failure
    saved = await mcp_servers.save(
        user_id,
        name,
        url=url,
        token=parsed.token,
        enabled=parsed.enabled,
    )
    if saved is None:
        return error("url is required", 400)
    return web.json_response(
        {"name": saved.name, "url": saved.url, "enabled": saved.enabled}
    )


def _parse_mcp_server(raw: dict) -> CreateMcpsServerInput | None:
    """Validate mcp-server body."""
    if not isinstance(raw, dict):
        return None
    return CreateMcpsServerInput.model_validate(raw, strict=False)


async def handle_list_shared_mcp(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    if not _admin(request):
        return error("forbidden", 403, err_type="forbidden")
    return web.json_response({"object": "list", "data": await mcp_servers.list_shared()})


async def handle_set_shared_mcp(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    if not _admin(request):
        return error("forbidden", 403, err_type="forbidden")
    name = request.match_info["name"].strip()
    if not name:
        return error("name is required", 400)
    raw, failure = await body(request)
    if failure is not None:
        return failure
    parsed = _parse_mcp_server(raw)
    if parsed is None:
        return error("url is required", 400)
    url, failure = mcp_url(parsed.url)
    if failure is not None:
        return failure
    saved = await mcp_servers.save_shared(
        name, url=url, token=parsed.token, enabled=parsed.enabled,
    )
    if saved is None:
        return error("url is required", 400)
    return web.json_response(saved)


async def handle_delete_shared_mcp(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    if not _admin(request):
        return error("forbidden", 403, err_type="forbidden")
    name = request.match_info["name"].strip()
    if not await mcp_servers.delete_shared(name):
        return error("Server not found", 404, code="server_not_found")
    return web.json_response({"name": name, "deleted": True})


async def handle_delete_mcp_server(request: web.Request) -> web.Response:
    if not db.configured():
        return _disabled()
    user_id = request.match_info["user_id"]
    if not _allowed(request, user_id):
        return error("forbidden", 403, err_type="forbidden")
    name = request.match_info["name"].strip()
    if not await mcp_servers.delete(user_id, name):
        return error("Server not found", 404, code="server_not_found")
    return web.json_response({"name": name, "deleted": True})


def _user(row) -> dict:
    return {
        "id": row.id,
        "login": row.login,
        "display_name": row.display_name,
        "role": row.role,
        "is_default": row.is_default,
        "created_at": _iso(row.created_at),
        "disabled_at": _iso(row.disabled_at),
    }


def _iso(value):
    return value.isoformat() if hasattr(value, "isoformat") else value
