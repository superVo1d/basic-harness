"""Users and their opaque API keys."""

from __future__ import annotations

import logging
import uuid

from agent.config import Settings
from agent.db import connection
from agent.domain.models import ApiKey, User
from agent.security import hash_api_key, key_prefix, new_api_key


logger = logging.getLogger(__name__)


def _user(row: dict) -> User:
    return User(
        id=row["id"],
        login=row["login"],
        display_name=row.get("display_name") or "",
        role=row.get("role") or "user",
        is_default=bool(row.get("is_default")),
        created_at=row.get("created_at"),
        disabled_at=row.get("disabled_at"),
    )


def _key(row: dict) -> ApiKey:
    return ApiKey(
        id=row["id"],
        user_id=row["user_id"],
        key_hash=row["key_hash"],
        prefix=row["prefix"],
        created_at=row.get("created_at"),
        last_used_at=row.get("last_used_at"),
        revoked_at=row.get("revoked_at"),
    )


async def get_user(user_id: str) -> User | None:
    async with connection() as conn:
        row = await conn.execute("SELECT * FROM users WHERE id = %s", (user_id,))
        data = await row.fetchone()
    return _user(data) if data else None


async def get_user_by_login(login: str) -> User | None:
    async with connection() as conn:
        row = await conn.execute("SELECT * FROM users WHERE login = %s", (login,))
        data = await row.fetchone()
    return _user(data) if data else None


async def list_users(limit: int = 50, offset: int = 0) -> list[User]:
    async with connection() as conn:
        rows = await conn.execute(
            "SELECT * FROM users ORDER BY created_at LIMIT %s OFFSET %s",
            (limit, offset),
        )
        data = await rows.fetchall()
    return [_user(row) for row in data]


async def create_user(
    login: str, display_name: str = "", role: str = "user"
) -> User:
    user_id = uuid.uuid4().hex
    async with connection() as conn:
        row = await conn.execute(
            """
            INSERT INTO users (id, login, display_name, role)
            VALUES (%s, %s, %s, %s)
            RETURNING *
            """,
            (user_id, login, display_name, role),
        )
        data = await row.fetchone()
    return _user(data)


async def default_user() -> User | None:
    async with connection() as conn:
        row = await conn.execute("SELECT * FROM users WHERE is_default")
        data = await row.fetchone()
    return _user(data) if data else None


async def _active_key_exists(conn, user_id: str) -> bool:
    row = await conn.execute(
        "SELECT 1 FROM api_keys WHERE user_id = %s AND revoked_at IS NULL LIMIT 1",
        (user_id,),
    )
    return await row.fetchone() is not None


async def issue_key(user_id: str, key: str | None = None) -> str:
    """Create a key and return it once. Only the hash is stored."""
    plaintext = key or new_api_key()
    async with connection() as conn:
        await conn.execute(
            """
            INSERT INTO api_keys (id, user_id, key_hash, prefix)
            VALUES (%s, %s, %s, %s)
            """,
            (uuid.uuid4().hex, user_id, hash_api_key(plaintext), key_prefix(plaintext)),
        )
    return plaintext


async def revoke_key(key_id: str) -> bool:
    async with connection() as conn:
        row = await conn.execute(
            "UPDATE api_keys SET revoked_at = now() WHERE id = %s AND revoked_at IS NULL",
            (key_id,),
        )
        return row.rowcount > 0


async def list_keys(user_id: str) -> list[ApiKey]:
    async with connection() as conn:
        rows = await conn.execute(
            """
            SELECT * FROM api_keys
            WHERE user_id = %s AND revoked_at IS NULL
            ORDER BY created_at DESC
            """,
            (user_id,),
        )
        data = await rows.fetchall()
    return [_key(row) for row in data]


async def authenticate(key: str) -> User | None:
    """Resolve a bearer key to an enabled user and touch ``last_used_at``."""
    if not key:
        return None
    async with connection() as conn:
        row = await conn.execute(
            """
            UPDATE api_keys AS k
            SET last_used_at = now()
            FROM users AS u
            WHERE k.key_hash = %s
              AND k.revoked_at IS NULL
              AND u.id = k.user_id
              AND u.disabled_at IS NULL
            RETURNING u.*
            """,
            (hash_api_key(key),),
        )
        data = await row.fetchone()
    return _user(data) if data else None


async def ensure_default_user() -> tuple[User, str | None]:
    """Guarantee the deployment's default user and one active key.

    Returns the generated key only when this call created it. A key supplied
    through ``DEFAULT_USER_KEY`` is already known to the deployment and is not
    returned or logged.
    """
    settings = Settings()
    user = await default_user()
    generated: str | None = None
    if user is None:
        user = await create_user(
            settings.default_user_login, display_name="Default", role="admin"
        )
        async with connection() as conn:
            await conn.execute(
                "UPDATE users SET is_default = true WHERE id = %s", (user.id,)
            )
        user = await get_user(user.id)
        logger.info("created default user %s", user.login)
    async with connection() as conn:
        if await _active_key_exists(conn, user.id):
            return user, None
    if settings.default_user_key:
        await issue_key(user.id, settings.default_user_key)
    else:
        generated = await issue_key(user.id)
        logger.warning(
            "generated API key for default user %s: %s", user.login, generated
        )
    return user, generated
