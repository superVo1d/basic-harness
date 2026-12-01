"""Synchronous per-user MCP token storage for worker threads.

The MCP clients run outside the event loop. This module keeps their token
lookups and OAuth results in the same ``mcp_tokens`` table the API writes to,
without borrowing an async connection from the pool. When ``DATABASE_URL`` is
empty it does nothing and the file-backed per-session store stays in charge.
"""

from __future__ import annotations

import json
import logging
import uuid

import psycopg
from psycopg.rows import dict_row

from agent.config import Settings
from agent.security import decrypt_mcp_token, encrypt_mcp_token


logger = logging.getLogger(__name__)


def configured() -> bool:
    return bool(Settings().database_url)


def _connect():
    settings = Settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not configured")
    return psycopg.connect(settings.database_url, row_factory=dict_row)


def load(user_id: str, server: str) -> dict | str | None:
    """Return the stored value: a JSON record or a plain static bearer token."""
    if not user_id or not configured():
        return None
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT ciphertext FROM mcp_tokens WHERE user_id = %s AND server = %s",
                (user_id, server),
            ).fetchone()
    except Exception as exc:
        logger.warning("mcp token load failed user=%s server=%s: %s",
                       user_id, server, exc)
        return None
    if not row:
        return None
    try:
        text = decrypt_mcp_token(row["ciphertext"])
    except Exception as exc:
        logger.warning("mcp token decrypt failed user=%s server=%s: %s",
                       user_id, server, exc)
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text
    return value if isinstance(value, dict) else text


def save(user_id: str, server: str, value: dict | str) -> None:
    """Write or replace a user's token. The value is encrypted before storage."""
    if not user_id or not configured():
        return
    text = json.dumps(value, ensure_ascii=False) if isinstance(
        value, dict) else str(value)
    ciphertext = encrypt_mcp_token(text)
    try:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO mcp_tokens (id, user_id, server, ciphertext)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (user_id, server)
                DO UPDATE SET ciphertext = EXCLUDED.ciphertext, updated_at = now()
                """,
                (uuid.uuid4().hex, user_id, server, ciphertext),
            )
            conn.commit()
    except Exception as exc:
        logger.warning("mcp token save failed user=%s server=%s: %s",
                       user_id, server, exc)


def delete(user_id: str, server: str) -> bool:
    if not user_id or not configured():
        return False
    try:
        with _connect() as conn:
            cursor = conn.execute(
                "DELETE FROM mcp_tokens WHERE user_id = %s AND server = %s",
                (user_id, server),
            )
            conn.commit()
            return cursor.rowcount > 0
    except Exception as exc:
        logger.warning("mcp token delete failed user=%s server=%s: %s",
                       user_id, server, exc)
        return False
