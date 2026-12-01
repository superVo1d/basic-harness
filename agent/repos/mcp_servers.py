"""Per-user MCP server registry. Tokens are encrypted at rest and never returned."""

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
        ciphertext = encrypt_mcp_token(token) if token is not None else None
        row = await conn.execute(
            """
            INSERT INTO mcp_servers (id, user_id, name, url, token_ciphertext, enabled)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (user_id, name) DO UPDATE SET
                url = EXCLUDED.url,
                token_ciphertext = COALESCE(EXCLUDED.token_ciphertext, mcp_servers.token_ciphertext),
                enabled = EXCLUDED.enabled,
                updated_at = now()
            RETURNING *
            """,
            (uuid.uuid4().hex, user_id, name, url_value, ciphertext, enabled_value),
        )
        data = await row.fetchone()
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


async def delete(user_id: str, name: str) -> bool:
    async with connection() as conn:
        row = await conn.execute(
            "DELETE FROM mcp_servers WHERE user_id = %s AND name = %s",
            (user_id, name),
        )
        return row.rowcount > 0
