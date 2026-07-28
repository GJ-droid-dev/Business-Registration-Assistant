"""Main orchestrator for the data ingestion pipeline.

Reads sources.yaml, fetches content, cleans it, chunks it, generates
embeddings, and upserts everything into Pinecone and Neon Postgres.
Supports hash-based change detection to skip unchanged sources.

Run manually:
    python -m ingestion.ingest --full
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import structlog
import yaml
from dotenv import load_dotenv

# Ensure environment is loaded before any app imports
load_dotenv()

from app.db.connection import close_pool, create_pool, get_pool
from app.db.queries import create_alert, get_source_by_url, upsert_chunk, upsert_source
from ingestion.chunker import create_chunks
from ingestion.cleaner import CleanError, clean_html
from ingestion.embedder import Embedder
from ingestion.indexer import Indexer
from ingestion.scraper import ScrapeError, fetch_html

logger = structlog.get_logger()


def load_sources_yaml() -> list[dict[str, str]]:
    """Read the sources.yaml file."""
    yaml_path = Path(__file__).parent / "sources.yaml"
    with open(yaml_path, "r", encoding="utf-8") as f:
        sources = yaml.safe_load(f)
    return sources


async def process_source(
    source_conf: dict[str, str],
    embedder: Embedder,
    indexer: Indexer,
    force_reingest: bool = False,
) -> None:
    """Process a single source from scraping to indexing.

    Args:
        source_conf: Dict with url, title, category, scrape_method.
        embedder: Initialized Embedder instance.
        indexer: Initialized Indexer instance.
        force_reingest: If True, ignore hash matching and force re-ingest.
    """
    url = source_conf["url"]
    title = source_conf["title"]
    category = source_conf["category"]
    scrape_method = source_conf["scrape_method"]
    
    pool = get_pool()
    now = datetime.now(tz=timezone.utc)
    
    logger.info("processing_source_start", url=url)

    # 1. Fetch current DB state to check for existing hash
    existing_source = await get_source_by_url(pool, url)
    existing_hash = existing_source["content_hash"] if existing_source else None

    # 2. Scrape
    try:
        raw_html = await fetch_html(url, scrape_method)
    except ScrapeError as e:
        await create_alert(
            pool,
            source_id=existing_source["id"] if existing_source else None,
            alert_type="broken_url",
            details=str(e),
        )
        return

    # 3. Clean
    try:
        cleaned_text = clean_html(raw_html, url)
    except CleanError as e:
        await create_alert(
            pool,
            source_id=existing_source["id"] if existing_source else None,
            alert_type="parse_error",
            details=str(e),
        )
        return

    # 4. Hash content and check for changes
    new_hash = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()
    if not force_reingest and existing_hash == new_hash:
        logger.info("source_unchanged_skipping", url=url)
        # Update last_scraped timestamp but skip embedding/indexing
        await upsert_source(
            pool,
            url=url,
            title=title,
            category=category,
            content_hash=new_hash,
            last_scraped=now,
        )
        return

    logger.info("source_changed_processing", url=url)

    # If it changed (and isn't new), log an alert for manual review
    # if it's a significant change (this is a simple heuristic).
    if existing_hash and not force_reingest:
        await create_alert(
            pool,
            source_id=existing_source["id"],
            alert_type="content_changed",
            details=f"Content hash changed from {existing_hash[:8]} to {new_hash[:8]}",
        )

    # Ensure source exists in DB to get the ID for chunks
    source_id = await upsert_source(
        pool,
        url=url,
        title=title,
        category=category,
        content_hash=new_hash,
        last_scraped=now,
    )

    # 5. Chunk
    chunks = create_chunks(cleaned_text, source_id)
    if not chunks:
        logger.warning("no_chunks_generated", url=url)
        return

    # 6. Embed
    texts_to_embed = [c["text"] for c in chunks]
    vectors = embedder.encode_batch(texts_to_embed)

    # 7. Index (Pinecone)
    # Prepare metadata for Pinecone
    date_str = now.strftime("%Y-%m-%d")
    pinecone_metadata = []
    for chunk in chunks:
        meta = {
            "chunk_id": chunk["chunk_id"],
            "source_url": url,
            "page_title": title,
            "category": category,
            "scrape_date": date_str,
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
        }
        if chunk["heading"]:
            meta["heading"] = chunk["heading"]
        pinecone_metadata.append(meta)

    indexer.upsert_batch(vectors, pinecone_metadata, namespace=category)

    # 8. Update DB (chunks table)
    for chunk in chunks:
        await upsert_chunk(
            pool,
            chunk_id=chunk["chunk_id"],
            source_id=source_id,
            chunk_index=chunk["chunk_index"],
            heading=chunk.get("heading"),
            token_count=chunk.get("token_count"),
        )
        
    logger.info("processing_source_complete", url=url, chunks_indexed=len(chunks))


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run the data ingestion pipeline.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Force re-ingestion of all sources, ignoring hash matches.",
    )
    args = parser.parse_args()

    logger.info("ingestion_pipeline_started", force_full=args.full)

    # Initialize external resources
    await create_pool()
    try:
        # Load heavy ML model once
        embedder = Embedder()
        # Connect to Pinecone once
        indexer = Indexer()
        
        sources = load_sources_yaml()
        logger.info("loaded_sources_yaml", count=len(sources))

        for source in sources:
            try:
                await process_source(
                    source,
                    embedder,
                    indexer,
                    force_reingest=args.full,
                )
            except Exception as e:
                logger.exception("unhandled_error_processing_source", url=source["url"], error=str(e))
                
    finally:
        await close_pool()
        logger.info("ingestion_pipeline_finished")


if __name__ == "__main__":
    asyncio.run(main())
