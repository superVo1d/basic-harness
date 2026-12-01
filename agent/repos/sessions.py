"""Session and transcript persistence in Postgres.

The repository is deliberately dumb: it reads and writes rows. The ``Session``
domain object owns the in-memory history and decides when to persist.
"""

from __future__ import annotations

from datetime import datetime, timezone

from psycopg.types.json import Jsonb

from agent.db import connection
from agent.domain.models import SessionRecord
from agent.workspace import remove_workspace


def _record(row: dict) -> SessionRecord:
    return SessionRecord(
        id=row["id"],
        user_id=row["user_id"],
        title=row.get("title"),
        parent_id=row.get("parent_id"),
        role=row.get("role") or "main",
        delegation_depth=int(row.get("delegation_depth") or 0),
        goal=row.get("goal"),
        mcp=row.get("mcp"),
        created_at=row.get("created_at"),
        updated_at=row.get("updated_at"),
    )


async def load(session, user_id: str) -> bool:
    """Fill a Session from Postgres. False when it does not exist for this user."""
    async with connection() as conn:
        row = await conn.execute(
            "SELECT * FROM sessions WHERE id = %s AND user_id = %s",
            (session.id, user_id),
        )
        data = await row.fetchone()
        if not data:
            return False
        messages = await conn.execute(
            "SELECT role, content, tool_calls, tool_call_id, skills_note, created_at "
            "FROM messages WHERE session_id = %s ORDER BY seq",
            (session.id,),
        )
        history = await messages.fetchall()
        summary = await conn.execute(
            "SELECT summary, summary_upto FROM sessions WHERE id = %s",
            (session.id,),
        )
        summary_row = await summary.fetchone()
    session.history = [_message(row) for row in history]
    session.title = data.get("title")
    session.parent_id = data.get("parent_id")
    session.role = data.get("role") or "main"
    session.delegation_depth = int(data.get("delegation_depth") or 0)
    session.goal = data.get("goal")
    session.mcp = data.get("mcp")
    session.created_at = data.get("created_at") or session.created_at
    session.summary = (summary_row or {}).get("summary")
    session.summary_upto = int((summary_row or {}).get("summary_upto") or 0)
    session.profile = data.get("profile")
    session.refresh_prompt()
    return True


def _message(row: dict) -> dict:
    message = {"role": row["role"], "content": row.get("content") or ""}
    created_at = row.get("created_at")
    if isinstance(created_at, datetime):
        message["created_at"] = created_at.isoformat()
    elif created_at:
        message["created_at"] = created_at
    calls = row.get("tool_calls")
    if calls:
        message["tool_calls"] = calls
    if row.get("tool_call_id"):
        message["tool_call_id"] = row["tool_call_id"]
    if row.get("skills_note"):
        message["skills_note"] = row["skills_note"]
    return message


async def save(session, user_id: str) -> bool:
    """Upsert the session and replace its transcript."""
    created = session.created_at
    if isinstance(created, str):
        try:
            created = datetime.fromisoformat(created)
        except ValueError:
            created = None
    async with connection() as conn:
        row = await conn.execute(
            """
            INSERT INTO sessions (
                id, user_id, title, parent_id, role, delegation_depth,
                goal, mcp, profile, summary, summary_upto, created_at, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, COALESCE(%s, now()), now())
            ON CONFLICT (id) DO UPDATE SET
                title = EXCLUDED.title,
                parent_id = EXCLUDED.parent_id,
                role = EXCLUDED.role,
                delegation_depth = EXCLUDED.delegation_depth,
                goal = EXCLUDED.goal,
                mcp = EXCLUDED.mcp,
                profile = EXCLUDED.profile,
                summary = EXCLUDED.summary,
                summary_upto = EXCLUDED.summary_upto,
                updated_at = now()
            WHERE sessions.user_id = EXCLUDED.user_id
            RETURNING id
            """,
            (
                session.id,
                user_id,
                session.title,
                session.parent_id,
                session.role,
                session.delegation_depth,
                session.goal,
                Jsonb(session.mcp) if session.mcp is not None else None,
                Jsonb(session.profile) if session.profile is not None else None,
                session.summary,
                session.summary_upto,
                created,
            ),
        )
        if await row.fetchone() is None:
            return False
        await conn.execute("DELETE FROM messages WHERE session_id = %s", (session.id,))
        if session.history:
            async with conn.cursor() as cursor:
                await cursor.executemany(
                    """
                    INSERT INTO messages (
                        session_id, seq, role, content, tool_calls, tool_call_id, skills_note,
                        created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            session.id,
                            index,
                            message.get("role") or "user",
                            message.get("content") or "",
                            Jsonb(message.get("tool_calls") or []),
                            message.get("tool_call_id"),
                            message.get("skills_note"),
                            message.get("created_at") or datetime.now(timezone.utc),
                        )
                        for index, message in enumerate(session.history)
                    ],
                )
    return True


async def list_rows(
    user_id: str,
    include_children: bool = False,
    limit: int = 50,
    offset: int = 0,
    *,
    parent_id: str | None = None,
) -> list[dict]:
    where = "WHERE s.user_id = %s"
    params: list = [user_id]
    if parent_id is not None:
        where += " AND s.parent_id = %s AND s.role = 'subagent'"
        params.append(parent_id)
    elif not include_children:
        where += " AND s.role = 'main' AND s.parent_id IS NULL"
    async with connection() as conn:
        rows = await conn.execute(
            f"""
            SELECT s.id, s.title, s.created_at, s.parent_id, s.role,
                   s.delegation_depth, s.goal, s.mcp,
                   (SELECT count(*) FROM messages m WHERE m.session_id = s.id) AS messages
            FROM sessions s
            {where}
            ORDER BY s.created_at DESC
            LIMIT %s OFFSET %s
            """,
            (*params, limit, offset),
        )
        data = await rows.fetchall()
    return [
        {
            "id": row["id"],
            "title": row.get("title"),
            "created_at": row["created_at"].isoformat()
            if isinstance(row.get("created_at"), datetime)
            else row.get("created_at"),
            "messages": int(row.get("messages") or 0),
            "goal": row.get("goal"),
            "mcp": row.get("mcp"),
            "parent_id": row.get("parent_id"),
            "role": row.get("role") or "main",
            "delegation_depth": int(row.get("delegation_depth") or 0),
        }
        for row in data
    ]


async def can_open(session_id: str, user_id: str) -> bool:
    """Allow a new ID or an existing session owned by this user."""
    async with connection() as conn:
        result = await conn.execute(
            "SELECT user_id FROM sessions WHERE id = %s", (session_id,),
        )
        row = await result.fetchone()
    return row is None or row["user_id"] == user_id


async def delete(session_id: str, user_id: str, cascade: bool = True) -> bool:
    """Delete a session owned by the user. The FK cascades to children."""
    async with connection() as conn:
        row = await conn.execute(
            "DELETE FROM sessions WHERE id = %s AND user_id = %s",
            (session_id, user_id),
        )
        deleted = row.rowcount > 0
    if deleted:
        remove_workspace(session_id)
    return deleted


async def latest(user_id: str, include_children: bool = False) -> str | None:
    where = "WHERE user_id = %s"
    if not include_children:
        where += " AND role = 'main' AND parent_id IS NULL"
    async with connection() as conn:
        row = await conn.execute(
            f"SELECT id FROM sessions {where} ORDER BY created_at DESC LIMIT 1",
            (user_id,),
        )
        data = await row.fetchone()
    return data["id"] if data else None
