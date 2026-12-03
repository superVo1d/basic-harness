"""Synchronous per-user MCP server registry for worker threads.

The MCP clients run in worker threads. This module reads the same
``mcp_servers`` table the API writes, through the shared worker pool.
Tokens live in ``mcp_tokens``. When Postgres is not configured the file
catalog stays in charge.
"""

from __future__ import annotations

import logging

from agent.syncdb import configured, connection


logger = logging.getLogger(__name__)


def _server(row: dict) -> dict:
    return {
        "name": row["name"],
        "url": row["url"],
        "enabled": row["enabled"],
    }


def load(user_id: str) -> list[dict]:
    """Enabled servers for this user."""
    if not user_id or not configured():
        return []
    try:
        with connection() as conn:
            rows = conn.execute(
                """
                SELECT name, url, enabled
                FROM mcp_servers
                WHERE user_id = %s
                ORDER BY name
                """,
                (user_id,),
            ).fetchall()
    except Exception as exc:
        logger.warning("mcp server load failed for %s: %s", user_id, exc)
        return []
    return [_server(row) for row in rows]


def get(user_id: str, name: str) -> dict | None:
    if not user_id or not configured():
        return None
    try:
        with connection() as conn:
            row = conn.execute(
                """
                SELECT name, url, enabled
                FROM mcp_servers
                WHERE user_id = %s AND name = %s
                """,
                (user_id, name),
            ).fetchone()
    except Exception as exc:
        logger.warning("mcp server get failed for %s/%s: %s", user_id, name, exc)
        return None
    return _server(row) if row else None


def load_shared() -> list[dict]:
    """Deployment servers. Their credentials are read from mcp_tokens."""
    if not configured():
        return []
    try:
        with connection() as conn:
            rows = conn.execute(
                """
                SELECT name, url, enabled
                FROM mcp_servers
                WHERE user_id IS NULL
                ORDER BY name
                """
            ).fetchall()
    except Exception as exc:
        logger.warning("shared mcp load failed: %s", exc)
        return []
    return [_server(row) for row in rows]
