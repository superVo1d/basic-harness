"""Synchronous Postgres pool for worker threads.

MCP catalog and token reads happen inside a turn thread. Each lookup used to
open its own connection beside the async pool. This pool is the only sync
door to the database.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import threading

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from agent.config import Settings


logger = logging.getLogger(__name__)

_pool: ConnectionPool | None = None
_lock = threading.Lock()


def configured() -> bool:
    return bool(Settings().database_url)


def open_pool() -> None:
    """Open the pool once. A missing database leaves it closed."""
    global _pool
    if _pool is not None or not configured():
        return
    with _lock:
        if _pool is not None or not configured():
            return
        settings = Settings()
        pool = ConnectionPool(
            settings.database_url,
            min_size=settings.db_pool_min,
            max_size=settings.db_pool_max,
            kwargs={"row_factory": dict_row},
            open=True,
            name="worker",
        )
        _pool = pool
        logger.info("worker database pool max=%s", settings.db_pool_max)


def close_pool() -> None:
    global _pool
    with _lock:
        pool, _pool = _pool, None
    if pool is not None:
        pool.close()


@contextmanager
def connection():
    """Borrow a connection. Commit on success, roll back on failure."""
    open_pool()
    if _pool is None:
        raise RuntimeError("DATABASE_URL is not configured")
    with _pool.connection() as conn:
        try:
            yield conn
        except BaseException:
            conn.rollback()
            raise
        else:
            conn.commit()
