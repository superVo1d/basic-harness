"""Per-user MCP credentials. Tokens are encrypted at rest and never returned."""

from __future__ import annotations

import uuid

from agent.db import connection
from agent.domain.models import McpToken
from agent.security import decrypt_mcp_token, encrypt_mcp_token


def _token(row: dict) -> McpToken:
    return McpToken(
        id=row["id"],
        user_id=row["user_id"],
        server=row["server"],
        ciphertext=row["ciphertext"],
        created_at=row.get("created_at"),
        updated_at=row.get("updated_at"),
    )


async def save(user_id: str, server: str, token: str) -> McpToken:
    """Create or replace a user's token for one MCP server."""
    ciphertext = encrypt_mcp_token(token)
    async with connection() as conn:
        row = await conn.execute(
            """
            INSERT INTO mcp_tokens (id, user_id, server, ciphertext)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (user_id, server) WHERE user_id IS NOT NULL
            DO UPDATE SET ciphertext = EXCLUDED.ciphertext, updated_at = now()
            RETURNING *
            """,
            (uuid.uuid4().hex, user_id, server, ciphertext),
        )
        data = await row.fetchone()
    return _token(data)


async def load(user_id: str, server: str) -> str | None:
    """Decrypt the token for internal use. Never expose this through HTTP."""
    async with connection() as conn:
        row = await conn.execute(
            "SELECT ciphertext FROM mcp_tokens WHERE user_id = %s AND server = %s",
            (user_id, server),
        )
        data = await row.fetchone()
    if not data:
        return None
    return decrypt_mcp_token(data["ciphertext"])


async def list_servers(user_id: str) -> list[str]:
    """Names only: callers never receive the ciphertext."""
    async with connection() as conn:
        rows = await conn.execute(
            "SELECT server FROM mcp_tokens WHERE user_id = %s ORDER BY server",
            (user_id,),
        )
        data = await rows.fetchall()
    return [row["server"] for row in data]


async def delete(user_id: str, server: str) -> bool:
    async with connection() as conn:
        row = await conn.execute(
            "DELETE FROM mcp_tokens WHERE user_id = %s AND server = %s",
            (user_id, server),
        )
        return row.rowcount > 0
