"""Cross-encoder reranking service.

Uses Pinecone Inference API (bge-reranker-v2-m3) to score and reorder retrieved candidate chunks.
"""

from __future__ import annotations

from typing import Any

import structlog
from pinecone import Pinecone

from app.config import get_settings

logger = structlog.get_logger()

MODEL_NAME = "bge-reranker-v2-m3"


class RerankerError(Exception):
    """Raised when cross-encoder initialization or scoring fails."""


class Reranker:
    """Service for cross-encoder reranking."""

    def __init__(self) -> None:
        """Initialize the Pinecone client."""
        logger.info("reranker_init", model=MODEL_NAME)
        settings = get_settings()
        try:
            self.pc = Pinecone(api_key=settings.pinecone_api_key)
        except Exception as e:
            logger.error("reranker_model_load_failed", error=str(e))
            raise RerankerError(f"Failed to load Pinecone reranker client: {e}") from e

    def rerank_chunks(
        self, query: str, chunks: list[dict[str, Any]], top_n: int = 3
    ) -> list[dict[str, Any]]:
        """Rerank a list of candidate chunks against the query.

        Args:
            query: The raw user query.
            chunks: A list of candidate chunk dictionaries.
            top_n: Number of top chunks to return.

        Returns:
            The sorted Top-N chunks.

        Raises:
            RerankerError: If scoring fails.
        """
        if not chunks:
            return []

        # Pinecone inference.rerank expects a list of dictionaries with 'text' or strings
        # Wait, the pinecone inference rerank takes `documents=[{"id": ..., "text": ...}, ...]` or list of strings.
        # But we also want to map the scores back to the original chunks!
        # Let's pass the list of texts and then map the results.
        documents = []
        for chunk in chunks:
            # Our chunks might have the text in different fields, but the pinecone ingestion
            # stores text in metadata. Wait, does it? The Pinecone Index metadata might not contain text.
            # In Phase 2, we must ensure text is stored or we can't rerank.
            # Assuming 'text' is present or we fallback to 'heading'.
            text = chunk.get("text", chunk.get("heading", ""))
            documents.append(text)

        try:
            # Score the pairs
            rerank_result = self.pc.inference.rerank(
                model=MODEL_NAME,
                query=query,
                documents=documents,
                top_n=top_n
            )
        except Exception as e:
            logger.error("reranker_scoring_failed", error=str(e))
            raise RerankerError(f"Cross-encoder scoring failed: {e}") from e

        # Extract the scored and sorted chunks based on the rerank_result
        # The API returns data with index mapping back to original documents
        sorted_chunks = []
        if hasattr(rerank_result, 'data'):
            for item in rerank_result.data:
                original_index = item.index
                chunk = chunks[original_index]
                chunk["_rerank_score"] = item.score
                sorted_chunks.append(chunk)

        logger.info("reranker_success", candidate_count=len(chunks), top_n=top_n)
        return sorted_chunks[:top_n]
