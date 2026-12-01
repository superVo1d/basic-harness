"""Synchronous per-user MCP server registry for worker threads.

The MCP clients run in worker threads. This module reads the same
``mcp_servers`` table the API writes, without borrowing the async pool.
When Postgres is not configured it returns nothing and the file-backed
``data/mcp.json`` fallback stays in charge.
"""

from __future__ import annotations

import logging

import psycopg
from psycopg.rows import dict_row

from agent.config import Settings
from agent.security import decrypt_mcp_token


logger = logging.getLogger(__name__)


def configured() -> bool:
    return bool(Settings().database_url)


def _connect():
    settings = Settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not configured")
    return psycopg.connect(settings.database_url, row_factory=dict_row)


def _server(row: dict) -> dict:
    token = None
    if row.get("token_ciphertext"):
        try:
            token = decrypt_mcp_token(row["token_ciphertext"])
        except Exception as exc:
            logger.warning(
                "mcp server token decrypt failed for %s/%s: %s",
                row.get("user_id"),
                row.get("name"),
                exc,
            )
    return {
        "name": row["name"],
        "url": row["url"],
        "token": token,
        "enabled": row["enabled"],
    }


def load(user_id: str) -> list[dict]:
    """Enabled servers for this user, with decrypted tokens."""
    if not user_id or not configured():
        return []
    try:
        with _connect() as conn:
            rows = conn.execute(
                """
                SELECT user_id, name, url, token_ciphertext, enabled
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
        with _connect() as conn:
            row = conn.execute(
                """
                SELECT user_id, name, url, token_ciphertext, enabled
                FROM mcp_servers
                WHERE user_id = %s AND name = %s
                """,
                (user_id, name),
            ).fetchone()
    except Exception as exc:
        logger.warning("mcp server get failed for %s/%s: %s", user_id, name, exc)
        return None
    return _server(row) if row else None


def token(user_id: str, name: str) -> str | None:
    server = get(user_id, name)
    return server.get("token") if server else None
