"""Pinecone indexing logic.

Handles upserting embedding vectors and their associated metadata into
the correct Pinecone namespace.
"""

from __future__ import annotations

from typing import Any

import structlog
from pinecone import Pinecone

from app.config import get_settings

logger = structlog.get_logger()


class IndexerError(Exception):
    """Raised when Pinecone operations fail."""


class Indexer:
    """Wrapper for Pinecone index operations."""

    def __init__(self) -> None:
        """Initialize Pinecone client and connect to the index."""
        settings = get_settings()
        
        logger.info(
            "indexer_connecting",
            index_name=settings.pinecone_index_name
        )
        
        try:
            self.pc = Pinecone(api_key=settings.pinecone_api_key)
            self.index = self.pc.Index(settings.pinecone_index_name)
            logger.info("indexer_connected")
        except Exception as e:
            logger.error("indexer_connection_failed", error=str(e))
            raise IndexerError(f"Failed to connect to Pinecone: {e}") from e

    def upsert_batch(
        self,
        vectors: list[list[float]],
        metadata_list: list[dict[str, Any]],
        namespace: str,
    ) -> None:
        """Upsert a batch of vectors with metadata to Pinecone.

        Args:
            vectors: List of 1024-dim float vectors.
            metadata_list: List of metadata dicts corresponding to the vectors.
                Must contain at minimum 'chunk_id', but should also contain
                'source_url', 'page_title', 'category', 'scrape_date', etc.
            namespace: The Pinecone namespace to upsert into.

        Raises:
            IndexerError: If the upsert operation fails.
            ValueError: If the lengths of vectors and metadata_list don't match.
        """
        if not vectors:
            return

        if len(vectors) != len(metadata_list):
            raise ValueError(
                f"Length mismatch: {len(vectors)} vectors but "
                f"{len(metadata_list)} metadata items."
            )

        # Pinecone upsert format: list of tuples (id, vector, metadata)
        records = []
        for vec, meta in zip(vectors, metadata_list):
            # Extract chunk_id to use as the Pinecone vector ID, but keep
            # it in metadata too if desired (though ID is usually sufficient).
            vec_id = meta["chunk_id"]
            records.append((vec_id, vec, meta))

        try:
            self.index.upsert(vectors=records, namespace=namespace)
            logger.info(
                "indexer_upserted_batch",
                count=len(records),
                namespace=namespace
            )
        except Exception as e:
            logger.error("indexer_upsert_failed", error=str(e), namespace=namespace)
            raise IndexerError(f"Failed to upsert to namespace {namespace}: {e}") from e
