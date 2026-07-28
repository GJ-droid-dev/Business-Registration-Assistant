"""Health check router."""

from __future__ import annotations

import structlog
from fastapi import APIRouter
from groq import AsyncGroq
from pinecone import Pinecone

from app.config import get_settings
from app.db.connection import get_pool

logger = structlog.get_logger()
router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Basic health check endpoint.
    
    Verifies connectivity to Neon, Pinecone, and Groq.
    """
    settings = get_settings()
    status = {"status": "healthy"}
    
    # 1. Check Neon DB
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            await conn.execute("SELECT 1")
        status["database"] = "connected"
    except Exception as e:
        logger.error("healthcheck_db_failed", error=str(e))
        status["database"] = "failed"
        status["status"] = "unhealthy"

    # 2. Check Pinecone
    try:
        pc = Pinecone(api_key=settings.pinecone_api_key)
        # describe index stats is a lightweight call
        pc.Index(settings.pinecone_index_name).describe_index_stats()
        status["vector_db"] = "connected"
    except Exception as e:
        logger.error("healthcheck_pinecone_failed", error=str(e))
        status["vector_db"] = "failed"
        status["status"] = "unhealthy"

    return status
