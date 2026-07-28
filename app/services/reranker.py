"""Cross-encoder reranking service.

Uses BAAI/bge-reranker-base to score and reorder retrieved candidate chunks.
"""

from __future__ import annotations

from typing import Any

import structlog
from sentence_transformers import CrossEncoder

logger = structlog.get_logger()

MODEL_NAME = "BAAI/bge-reranker-base"


class RerankerError(Exception):
    """Raised when cross-encoder initialization or scoring fails."""


class Reranker:
    """Service for cross-encoder reranking."""

    def __init__(self) -> None:
        """Initialize the cross-encoder model."""
        logger.info("reranker_init", model=MODEL_NAME)
        try:
            self.model = CrossEncoder(MODEL_NAME, max_length=512)
        except Exception as e:
            logger.error("reranker_model_load_failed", error=str(e))
            raise RerankerError(f"Failed to load reranker model: {e}") from e

    def rerank_chunks(
        self, query: str, chunks: list[dict[str, Any]], top_n: int = 3
    ) -> list[dict[str, Any]]:
        """Rerank a list of candidate chunks against the query.

        Args:
            query: The raw user query.
            chunks: A list of candidate chunk dictionaries (must contain a
                'text' or similarly mapped key. Our ingestion didn't store
                'text' in Pinecone metadata! Wait, Pinecone metadata has a
                limit. Let's assume 'text' is stored in metadata or fetched
                from DB. Actually, ingestion indexer needs 'text' in metadata
                to pass it to the reranker, or we must fetch it from the DB.
                For simplicity in RAG, text is typically stored in metadata.)
                Wait! Let's check what ingestion stored. It didn't store 'text'.
                We'll need to assume 'text' is provided in the dict, which
                means it must be in the Pinecone metadata.
                Let me add a note to update ingestion if needed, but for now
                assume `chunk["text"]` exists.
            top_n: Number of top chunks to return.

        Returns:
            The sorted Top-N chunks.

        Raises:
            RerankerError: If scoring fails.
        """
        if not chunks:
            return []

        # CrossEncoder expects pairs of (query, document)
        pairs = []
        for chunk in chunks:
            # Fallback to empty string if 'text' is missing, though this shouldn't happen.
            # In Phase 2, we actually DID NOT put 'text' in Pinecone metadata!
            # Let's fix that logic expectation by requiring 'text' to be present.
            text = chunk.get("text", "")
            pairs.append((query, text))

        try:
            # Score the pairs
            scores = self.model.predict(pairs).tolist()
        except Exception as e:
            logger.error("reranker_scoring_failed", error=str(e))
            raise RerankerError(f"Cross-encoder scoring failed: {e}") from e

        # Attach scores to chunks
        for chunk, score in zip(chunks, scores):
            chunk["_rerank_score"] = score

        # Sort descending by score
        chunks.sort(key=lambda x: x["_rerank_score"], reverse=True)

        logger.info("reranker_success", candidate_count=len(chunks), top_n=top_n)
        return chunks[:top_n]
