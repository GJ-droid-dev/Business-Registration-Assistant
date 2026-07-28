"""SQL query functions for the biz-reg-india application.

Each function in this module maps to a specific database operation. All
queries use asyncpg parameterized statements ($1, $2, …) — never f-strings
or string concatenation — to prevent SQL injection.

All public functions accept a ``pool`` argument (asyncpg Pool) so callers
can pass the live pool or a test pool without global state coupling.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

import asyncpg
import structlog

logger = structlog.get_logger()


# ── Type aliases ─────────────────────────────────────────────────────────────
SourceRecord = dict[str, Any]
ChunkRecord = dict[str, Any]


# ── Sources ───────────────────────────────────────────────────────────────────

async def get_sources(
    pool: asyncpg.Pool,
    *,
    category: str | None = None,
    active_only: bool = True,
) -> list[SourceRecord]:
    """Retrieve source records from the sources table.

    Args:
        pool: The active asyncpg connection pool.
        category: If provided, filter by category (e.g. ``'gst'``).
            Must be a valid Pinecone namespace value.
        active_only: If True (default), return only ``is_active = TRUE`` rows.

    Returns:
        A list of source records as dicts with keys:
        ``id``, ``url``, ``title``, ``category``, ``last_scraped``,
        ``content_hash``, ``is_active``, ``created_at``.
    """
    conditions: list[str] = []
    params: list[Any] = []
    idx = 1

    if active_only:
        conditions.append(f"is_active = TRUE")

    if category is not None:
        conditions.append(f"category = ${idx}")
        params.append(category)
        idx += 1

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    query = f"SELECT * FROM sources {where_clause} ORDER BY id"

    async with pool.acquire() as conn:
        rows = await conn.fetch(query, *params)

    return [dict(row) for row in rows]


async def upsert_source(
    pool: asyncpg.Pool,
    *,
    url: str,
    title: str,
    category: str,
    content_hash: str | None = None,
    last_scraped: datetime | None = None,
) -> int:
    """Insert or update a source record (upsert by URL).

    On conflict with an existing URL, updates ``title``, ``category``,
    ``content_hash``, and ``last_scraped`` in place.

    Args:
        pool: The active asyncpg connection pool.
        url: The canonical source URL. Must be unique in the table.
        title: Human-readable page title.
        category: Pinecone namespace category (e.g. ``'mca'``).
        content_hash: SHA-256 of the cleaned page content, or None if not
            yet scraped.
        last_scraped: Timestamp of the most recent successful scrape, or
            None if not yet scraped.

    Returns:
        The ``id`` of the inserted or updated source row.
    """
    if last_scraped is None:
        last_scraped = datetime.now(tz=timezone.utc) if content_hash else None

    query = """
        INSERT INTO sources (url, title, category, content_hash, last_scraped)
        VALUES ($1, $2, $3, $4, $5)
        ON CONFLICT (url) DO UPDATE
            SET title        = EXCLUDED.title,
                category     = EXCLUDED.category,
                content_hash = COALESCE(EXCLUDED.content_hash, sources.content_hash),
                last_scraped = COALESCE(EXCLUDED.last_scraped, sources.last_scraped)
        RETURNING id
    """

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            query, url, title, category, content_hash, last_scraped
        )

    source_id: int = row["id"]
    logger.info("source_upserted", source_id=source_id, url=url, category=category)
    return source_id


async def get_source_by_url(pool: asyncpg.Pool, url: str) -> SourceRecord | None:
    """Look up a single source by its URL.

    Args:
        pool: The active asyncpg connection pool.
        url: The exact source URL to look up.

    Returns:
        A source record dict, or None if the URL is not in the corpus.
    """
    query = "SELECT * FROM sources WHERE url = $1"
    async with pool.acquire() as conn:
        row = await conn.fetchrow(query, url)

    return dict(row) if row else None


# ── Query logs ────────────────────────────────────────────────────────────────

async def log_query(
    pool: asyncpg.Pool,
    *,
    raw_query: str,
    classification: str,
    latency_ms: int,
    retrieval_score: float | None = None,
    was_refused: bool = False,
) -> None:
    """Insert an anonymized query log entry.

    The raw query is SHA-256 hashed before storage. The hash is
    irreversible — the original text is never persisted. This satisfies
    the privacy requirement: no PII is retained in logs.

    Args:
        pool: The active asyncpg connection pool.
        raw_query: The original user query (used only for hashing).
        classification: One of ``'factual'``, ``'advisory'``,
            ``'out_of_scope'``, or ``'pii_detected'``.
        latency_ms: Total end-to-end pipeline latency in milliseconds.
        retrieval_score: Cosine similarity of the top-ranked chunk, or
            None for refused/rejected queries (no retrieval performed).
        was_refused: True if the pipeline returned a refusal/rejection.
    """
    query_hash = hashlib.sha256(raw_query.encode()).hexdigest()

    query = """
        INSERT INTO query_logs
            (query_hash, classification, latency_ms, retrieval_score, was_refused)
        VALUES ($1, $2, $3, $4, $5)
    """

    async with pool.acquire() as conn:
        await conn.execute(
            query, query_hash, classification, latency_ms, retrieval_score, was_refused
        )

    logger.info(
        "query_logged",
        query_hash=query_hash[:12],  # log only the first 12 chars for traceability
        classification=classification,
        latency_ms=latency_ms,
        was_refused=was_refused,
    )


# ── Scrape alerts ─────────────────────────────────────────────────────────────

async def create_alert(
    pool: asyncpg.Pool,
    *,
    source_id: int | None,
    alert_type: str,
    details: str | None = None,
) -> int:
    """Create a scrape alert record for a broken URL or content change.

    Args:
        pool: The active asyncpg connection pool.
        source_id: Foreign key to the ``sources`` table row, or None if the
            source record is unknown (e.g. URL parsing failure).
        alert_type: One of ``'broken_url'``, ``'content_changed'``,
            or ``'parse_error'``.
        details: Optional human-readable description of the failure.

    Returns:
        The ``id`` of the newly created alert row.
    """
    valid_types = {"broken_url", "content_changed", "parse_error"}
    if alert_type not in valid_types:
        raise ValueError(
            f"alert_type must be one of {valid_types}, got: {alert_type!r}"
        )

    query = """
        INSERT INTO scrape_alerts (source_id, alert_type, details)
        VALUES ($1, $2, $3)
        RETURNING id
    """

    async with pool.acquire() as conn:
        row = await conn.fetchrow(query, source_id, alert_type, details)

    alert_id: int = row["id"]
    logger.warning(
        "scrape_alert_created",
        alert_id=alert_id,
        source_id=source_id,
        alert_type=alert_type,
    )
    return alert_id


# ── Chunks ────────────────────────────────────────────────────────────────────

async def upsert_chunk(
    pool: asyncpg.Pool,
    *,
    chunk_id: str,
    source_id: int,
    chunk_index: int,
    heading: str | None = None,
    token_count: int | None = None,
) -> None:
    """Insert or replace a chunk metadata record.

    The ``chunk_id`` is the deterministic Pinecone vector ID in the format
    ``{source_id}_{chunk_index}`` (e.g. ``'14_3'``). On conflict, the record
    is replaced to reflect re-ingestion of changed content.

    Args:
        pool: The active asyncpg connection pool.
        chunk_id: Pinecone vector ID matching ``{source_id}_{chunk_index}``.
        source_id: Foreign key to the parent source row.
        chunk_index: Zero-based chunk position within the source document.
        heading: The section heading under which this chunk falls, if any.
        token_count: Approximate token count of the chunk text.
    """
    query = """
        INSERT INTO chunks (id, source_id, chunk_index, heading, token_count)
        VALUES ($1, $2, $3, $4, $5)
        ON CONFLICT (id) DO UPDATE
            SET source_id   = EXCLUDED.source_id,
                chunk_index = EXCLUDED.chunk_index,
                heading     = EXCLUDED.heading,
                token_count = EXCLUDED.token_count
    """

    async with pool.acquire() as conn:
        await conn.execute(
            query, chunk_id, source_id, chunk_index, heading, token_count
        )

# ── Query Logs ────────────────────────────────────────────────────────────────

async def log_query(
    pool: asyncpg.Pool,
    *,
    query_hash: str,
    classification: str,
    latency_ms: int | None = None,
    retrieval_score: float | None = None,
    was_refused: bool = False,
) -> None:
    """Log an anonymized query event.

    Args:
        pool: The active asyncpg connection pool.
        query_hash: SHA-256 hash of the raw user query.
        classification: e.g. 'factual', 'advisory', 'out_of_scope', 'pii_detected'.
        latency_ms: Total processing time in milliseconds.
        retrieval_score: Top-1 chunk cosine similarity score, if any.
        was_refused: True if the LLM or system refused to answer.
    """
    query = """
        INSERT INTO query_logs (query_hash, classification, latency_ms, retrieval_score, was_refused)
        VALUES ($1, $2, $3, $4, $5)
    """
    async with pool.acquire() as conn:
        await conn.execute(
            query, query_hash, classification, latency_ms, retrieval_score, was_refused
        )

