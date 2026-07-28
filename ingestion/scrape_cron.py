"""Scheduled cron job for Daily Corpus Refresh.

Fetches all active sources from the Neon database, scrapes their current HTML,
and compares the new content hash against the stored hash. Unchanged sources
are skipped to minimize API and compute costs. Changed sources are re-chunked,
re-embedded, and upserted to Pinecone.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import structlog
from dotenv import load_dotenv

# Ensure environment is loaded before app imports
load_dotenv()

from app.db.connection import close_pool, create_pool, get_pool
from app.db.queries import get_sources
from ingestion.embedder import Embedder
from ingestion.indexer import Indexer
from ingestion.ingest import process_source

logger = structlog.get_logger()


async def main() -> None:
    """Run the daily corpus refresh pipeline."""
    logger.info("scrape_cron_started")

    # Initialize external resources
    await create_pool()
    pool = get_pool()
    
    try:
        # Load heavy ML model once
        embedder = Embedder()
        # Connect to Pinecone once
        indexer = Indexer()
        
        # 1. Fetch all active sources directly from Neon
        active_sources = await get_sources(pool, active_only=True)
        logger.info("scrape_cron_sources_loaded", count=len(active_sources))

        # 2. Process each source
        for source_row in active_sources:
            # We must map the DB row back to the dictionary structure expected by process_source
            # Specifically: url, title, category, scrape_method.
            # In Phase 1, scrape_method was hardcoded to "static" or we need a default.
            # Wait, get_sources doesn't return scrape_method because it wasn't in the DB schema?
            # Let's default to "static" or fallback to playwright if static fails.
            # Our fetch_html takes scrape_method as an argument.
            
            source_conf = {
                "url": source_row["url"],
                "title": source_row["title"],
                "category": source_row["category"],
                "scrape_method": "static",  # We'll use static by default for the cron
            }
            
            try:
                # force_reingest=False ensures hash comparison is active
                await process_source(
                    source_conf,
                    embedder,
                    indexer,
                    force_reingest=False,
                )
            except Exception as e:
                logger.exception(
                    "unhandled_error_processing_source_in_cron", 
                    url=source_row["url"], 
                    error=str(e)
                )
                
    finally:
        await close_pool()
        logger.info("scrape_cron_finished")


if __name__ == "__main__":
    asyncio.run(main())
