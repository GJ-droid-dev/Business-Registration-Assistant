"""Vector embedding logic for ingestion.

Uses Pinecone Inference API (multilingual-e5-large) to encode text chunks into 1024-dim vectors.
"""

from __future__ import annotations

import structlog
from pinecone import Pinecone

from app.config import get_settings

logger = structlog.get_logger()

MODEL_NAME = "multilingual-e5-large"


class EmbeddingError(Exception):
    """Raised when model loading or encoding fails."""


class Embedder:
    """Wrapper for the Pinecone embedding model."""

    def __init__(self) -> None:
        """Initialize Pinecone client."""
        logger.info("embedder_init", model=MODEL_NAME)
        settings = get_settings()
        try:
            self.pc = Pinecone(api_key=settings.pinecone_api_key)
            logger.info("embedder_ready")
        except Exception as e:
            logger.error("embedder_init_failed", error=str(e))
            raise EmbeddingError(f"Failed to init Pinecone for embedder: {e}") from e

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of texts into vectors.

        Args:
            texts: List of raw text chunks.

        Returns:
            List of 1024-dimensional float vectors.
            
        Raises:
            EmbeddingError: If encoding fails.
        """
        if not texts:
            return []
            
        batch_size = 96
        all_vectors = []
        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                embed_response = self.pc.inference.embed(
                    model=MODEL_NAME,
                    inputs=batch,
                    parameters={"input_type": "passage"}
                )
                all_vectors.extend([data["values"] for data in embed_response])
            return all_vectors
        except Exception as e:
            logger.error("embedder_encode_failed", error=str(e), count=len(texts))
            raise EmbeddingError(f"Failed to encode {len(texts)} chunks: {e}") from e
