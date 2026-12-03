"""MCP server registry. Credentials live in mcp_tokens and are never returned."""

from __future__ import annotations

import uuid

from agent.db import connection
from agent.domain.models import McpServer
from agent.security import encrypt_mcp_token


def _server(row: dict) -> McpServer:
    return McpServer(
        id=row["id"],
        user_id=row["user_id"],
        name=row["name"],
        url=row["url"],
        enabled=row["enabled"],
        created_at=row.get("created_at"),
        updated_at=row.get("updated_at"),
    )


async def save(
    user_id: str,
    name: str,
    url: str | None = None,
    token: str | None = None,
    enabled: bool | None = None,
) -> McpServer | None:
    """Create or update one server. ``None`` keeps the stored value."""
    async with connection() as conn:
        row = await conn.execute(
            "SELECT url, enabled FROM mcp_servers WHERE user_id = %s AND name = %s",
            (user_id, name),
        )
        existing = await row.fetchone()
        if existing is None and not url:
            return None
        url_value = url or existing["url"]
        enabled_value = enabled if enabled is not None else (
            existing["enabled"] if existing else True)
        row = await conn.execute(
            """
            INSERT INTO mcp_servers (id, user_id, name, url, enabled)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (user_id, name) WHERE user_id IS NOT NULL DO UPDATE SET
                url = EXCLUDED.url,
                enabled = EXCLUDED.enabled,
                updated_at = now()
            RETURNING *
            """,
            (uuid.uuid4().hex, user_id, name, url_value, enabled_value),
        )
        data = await row.fetchone()
        if data and token is not None:
            await _put_token(conn, user_id, name, token)
    return _server(data) if data else None


async def get(user_id: str, name: str) -> McpServer | None:
    async with connection() as conn:
        row = await conn.execute(
            "SELECT * FROM mcp_servers WHERE user_id = %s AND name = %s",
            (user_id, name),
        )
        data = await row.fetchone()
    return _server(data) if data else None


async def list_servers(user_id: str) -> list[McpServer]:
    async with connection() as conn:
        rows = await conn.execute(
            "SELECT * FROM mcp_servers WHERE user_id = %s ORDER BY name",
            (user_id,),
        )
        data = await rows.fetchall()
    return [_server(row) for row in data]


def _public(row: dict) -> dict:
    return {
        "name": row["name"],
        "url": row["url"],
        "enabled": row["enabled"],
        "has_token": bool(row.get("has_token")),
    }


async def list_shared() -> list[dict]:
    """Shared servers. A token is present when mcp_tokens has a deployment row."""
    async with connection() as conn:
        rows = await conn.execute(
            """
            SELECT s.name, s.url, s.enabled, t.server IS NOT NULL AS has_token
            FROM mcp_servers s
            LEFT JOIN mcp_tokens t
                ON t.user_id IS NULL AND t.server = s.name
            WHERE s.user_id IS NULL
            ORDER BY s.name
            """
        )
        data = await rows.fetchall()
    return [_public(row) for row in data]


async def save_shared(
    name: str,
    url: str | None = None,
    token: str | None = None,
    enabled: bool | None = None,
) -> dict | None:
    """Create or update the deployment server. ``None`` keeps the stored value."""
    async with connection() as conn:
        row = await conn.execute(
            """
            SELECT url, enabled FROM mcp_servers
            WHERE user_id IS NULL AND name = %s
            """,
            (name,),
        )
        existing = await row.fetchone()
        if existing is None and not url:
            return None
        url_value = url or existing["url"]
        enabled_value = enabled if enabled is not None else (
            existing["enabled"] if existing else True)
        row = await conn.execute(
            """
            INSERT INTO mcp_servers (id, user_id, name, url, enabled)
            VALUES (%s, NULL, %s, %s, %s)
            ON CONFLICT (name) WHERE user_id IS NULL DO UPDATE SET
                url = EXCLUDED.url,
                enabled = EXCLUDED.enabled,
                updated_at = now()
            RETURNING name, url, enabled
            """,
            (uuid.uuid4().hex, name, url_value, enabled_value),
        )
        data = await row.fetchone()
        if data and token is not None:
            await _put_token(conn, None, name, token)
        if data:
            data = {**data, "has_token": await _has_shared_token(conn, name)}
    return _public(data) if data else None


async def delete_shared(name: str) -> bool:
    async with connection() as conn:
        await conn.execute(
            "DELETE FROM mcp_tokens WHERE user_id IS NULL AND server = %s",
            (name,),
        )
        row = await conn.execute(
            "DELETE FROM mcp_servers WHERE user_id IS NULL AND name = %s",
            (name,),
        )
        return row.rowcount > 0


async def delete(user_id: str, name: str) -> bool:
    async with connection() as conn:
        await conn.execute(
            "DELETE FROM mcp_tokens WHERE user_id = %s AND server = %s",
            (user_id, name),
        )
        row = await conn.execute(
            "DELETE FROM mcp_servers WHERE user_id = %s AND name = %s",
            (user_id, name),
        )
        return row.rowcount > 0


async def _put_token(conn, user_id: str | None, server: str, token: str) -> None:
    """Store a static bearer. ``None`` keeps the token already saved."""
    ciphertext = encrypt_mcp_token(token)
    if user_id is None:
        await conn.execute(
            """
            INSERT INTO mcp_tokens (id, user_id, server, ciphertext)
            VALUES (%s, NULL, %s, %s)
            ON CONFLICT (server) WHERE user_id IS NULL
            DO UPDATE SET ciphertext = EXCLUDED.ciphertext, updated_at = now()
            """,
            (uuid.uuid4().hex, server, ciphertext),
        )
        return
    await conn.execute(
        """
        INSERT INTO mcp_tokens (id, user_id, server, ciphertext)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (user_id, server) WHERE user_id IS NOT NULL
        DO UPDATE SET ciphertext = EXCLUDED.ciphertext, updated_at = now()
        """,
        (uuid.uuid4().hex, user_id, server, ciphertext),
    )


async def _has_shared_token(conn, name: str) -> bool:
    row = await conn.execute(
        "SELECT 1 FROM mcp_tokens WHERE user_id IS NULL AND server = %s",
        (name,),
    )
    return await row.fetchone() is not None
