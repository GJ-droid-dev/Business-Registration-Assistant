"""Vector embedding logic for ingestion.

Loads BAAI/bge-large-en-v1.5 and encodes text chunks into 1024-dim vectors.
"""

from __future__ import annotations

import structlog
from sentence_transformers import SentenceTransformer

logger = structlog.get_logger()

# BGE requires this exact prefix for optimal passage retrieval.
BGE_PASSAGE_PREFIX = "Represent this sentence: "
MODEL_NAME = "BAAI/bge-large-en-v1.5"

class EmbeddingError(Exception):
    """Raised when model loading or encoding fails."""


class Embedder:
    """Singleton-style wrapper for the embedding model."""

    def __init__(self) -> None:
        """Initialize the sentence transformer model.
        
        Downloads the model on first run; loads from cache subsequently.
        """
        logger.info("embedder_loading", model=MODEL_NAME)
        try:
            self.model = SentenceTransformer(MODEL_NAME)
            logger.info("embedder_loaded")
        except Exception as e:
            logger.error("embedder_load_failed", error=str(e))
            raise EmbeddingError(f"Failed to load model {MODEL_NAME}: {e}") from e

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of texts into vectors.

        Automatically prepends the required BGE prefix to each text.

        Args:
            texts: List of raw text chunks.

        Returns:
            List of 1024-dimensional float vectors.
            
        Raises:
            EmbeddingError: If encoding fails.
        """
        if not texts:
            return []
            
        prefixed_texts = [f"{BGE_PASSAGE_PREFIX}{t}" for t in texts]
        
        try:
            # We convert to list of floats for Pinecone compatibility
            embeddings = self.model.encode(prefixed_texts, convert_to_numpy=True)
            return [embedding.tolist() for embedding in embeddings]
        except Exception as e:
            logger.error("embedder_encode_failed", error=str(e), count=len(texts))
            raise EmbeddingError(f"Failed to encode {len(texts)} chunks: {e}") from e
