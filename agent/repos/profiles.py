"""Owner-scoped profiles with a file backend for local mode."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from psycopg.types.json import Jsonb

from agent import db
from agent.config import BASE_PATH


PROFILES_PATH = BASE_PATH / "data" / "profiles"


async def list_rows(user_id: str | None) -> list[dict]:
    if db.configured():
        async with db.connection() as conn:
            rows = await conn.execute(
                "SELECT config FROM session_profiles WHERE user_id = %s ORDER BY id",
                (user_id,),
            )
            return [row["config"] for row in await rows.fetchall()]
    return [json.loads(path.read_text()) for path in sorted(PROFILES_PATH.glob("*.json"))]


async def get(user_id: str | None, profile_id: str) -> dict | None:
    if db.configured():
        async with db.connection() as conn:
            rows = await conn.execute(
                "SELECT config FROM session_profiles WHERE user_id = %s AND id = %s",
                (user_id, profile_id),
            )
            row = await rows.fetchone()
            return row["config"] if row else None
    try:
        return json.loads(_path(profile_id).read_text())
    except FileNotFoundError:
        return None


async def save(user_id: str | None, config: dict, *, create: bool) -> bool:
    if db.configured():
        async with db.connection() as conn:
            if create:
                result = await conn.execute(
                    "INSERT INTO session_profiles (user_id, id, config) VALUES (%s, %s, %s)",
                    (user_id, config["id"], Jsonb(config)),
                )
            else:
                result = await conn.execute(
                    "UPDATE session_profiles SET config = %s WHERE user_id = %s AND id = %s",
                    (Jsonb(config), user_id, config["id"]),
                )
            return bool(result.rowcount)
    path = _path(config["id"])
    if not create and not path.is_file():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(config, handle, ensure_ascii=False)
            handle.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return True


async def delete(user_id: str | None, profile_id: str) -> bool:
    if db.configured():
        async with db.connection() as conn:
            result = await conn.execute(
                "DELETE FROM session_profiles WHERE user_id = %s AND id = %s",
                (user_id, profile_id),
            )
            return bool(result.rowcount)
    try:
        _path(profile_id).unlink()
    except FileNotFoundError:
        return False
    return True


def _path(profile_id: str) -> Path:
    return PROFILES_PATH / f"{profile_id}.json"
