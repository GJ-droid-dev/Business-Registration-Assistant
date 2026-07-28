"""Neon Postgres async connection pool.

Provides a module-level asyncpg connection pool that is initialized once
at FastAPI startup and cleanly closed at shutdown. All database interactions
use this pool via the `get_connection()` context manager.

Usage (in FastAPI lifespan):
    from app.db.connection import create_pool, close_pool

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await create_pool()
        yield
        await close_pool()
"""

from __future__ import annotations

import asyncpg
import structlog
from asyncpg import Pool

from app.config import get_settings

logger = structlog.get_logger()

# Module-level singleton pool — set by create_pool(), cleared by close_pool()
_pool: Pool | None = None


async def create_pool() -> None:
    """Initialize the asyncpg connection pool using NEON_DATABASE_URL.

    Must be called once at application startup (FastAPI lifespan).
    The connection string must include ``?sslmode=require`` as per Neon's
    security requirements.

    Raises:
        asyncpg.PostgresError: If the database is unreachable or credentials
            are invalid.
    """
    global _pool
    settings = get_settings()

    logger.info("db_pool_creating", dsn_prefix=settings.neon_database_url[:30])

    _pool = await asyncpg.create_pool(
        dsn=settings.neon_database_url,
        min_size=1,
        max_size=10,
        command_timeout=30,
        # Neon serverless requires SSL — the sslmode is embedded in the DSN
        # but we set ssl=True explicitly as a belt-and-suspenders guard.
        ssl=True,
    )

    logger.info("db_pool_created", min_size=1, max_size=10)


async def close_pool() -> None:
    """Gracefully close the connection pool at application shutdown.

    Safe to call even if the pool was never created (no-op in that case).
    """
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        logger.info("db_pool_closed")


def get_pool() -> Pool:
    """Return the active connection pool.

    Returns:
        The initialized asyncpg Pool instance.

    Raises:
        RuntimeError: If called before ``create_pool()`` has been awaited.
    """
    if _pool is None:
        raise RuntimeError(
            "Database pool is not initialized. "
            "Ensure create_pool() is called in the FastAPI lifespan."
        )
    return _pool
