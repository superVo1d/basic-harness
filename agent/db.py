"""Postgres access for the multi-user harness.

One async connection pool per process. No ORM: repositories execute SQL and
return plain domain records. When ``DATABASE_URL`` is empty the harness runs in
file mode (local development and the test suite).
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from agent.config import Settings


logger = logging.getLogger(__name__)

MIGRATIONS_PATH = Path(__file__).parent / "migrations"

_pool: AsyncConnectionPool | None = None
_pool_lock = asyncio.Lock()


def configured() -> bool:
    """True when the process has a database to talk to."""
    return bool(Settings().database_url)


async def get_pool() -> AsyncConnectionPool:
    """Open the pool lazily and keep it for the process lifetime."""
    global _pool
    if _pool is not None:
        return _pool
    async with _pool_lock:
        if _pool is not None:
            return _pool
        settings = Settings()
        if not settings.database_url:
            raise RuntimeError("DATABASE_URL is not configured")
        pool = AsyncConnectionPool(
            settings.database_url,
            min_size=settings.db_pool_min,
            max_size=settings.db_pool_max,
            open=False,
            kwargs={"row_factory": dict_row, "autocommit": False},
        )
        await pool.open(wait=True, timeout=30)
        _pool = pool
        return pool


async def close_pool() -> None:
    global _pool
    if _pool is None:
        return
    pool, _pool = _pool, None
    await pool.close()


@asynccontextmanager
async def connection():
    """Borrow a connection; commit on success, roll back on failure."""
    pool = await get_pool()
    async with pool.connection() as conn:
        try:
            yield conn
        except BaseException:
            await conn.rollback()
            raise
        else:
            await conn.commit()


async def migrate() -> list[str]:
    """Apply every ``.sql`` file in ``agent/migrations`` once, in name order."""
    applied: list[str] = []
    async with connection() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version text PRIMARY KEY,
                applied_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        rows = await conn.execute("SELECT version FROM schema_migrations")
        done = {row["version"] for row in await rows.fetchall()}
        for path in sorted(MIGRATIONS_PATH.glob("*.sql")):
            if path.name in done:
                continue
            logger.info("applying migration %s", path.name)
            await conn.execute(path.read_text(encoding="utf-8"))
            await conn.execute(
                "INSERT INTO schema_migrations (version) VALUES (%s)", (path.name,)
            )
            applied.append(path.name)
    return applied


async def health() -> bool:
    """Cheap readiness probe."""
    try:
        async with connection() as conn:
            await conn.execute("SELECT 1")
        return True
    except Exception as exc:
        logger.warning("database health check failed: %s", exc)
        return False
