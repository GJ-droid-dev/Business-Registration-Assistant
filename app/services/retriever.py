"""Vector database retrieval service.

Handles embedding user queries using Pinecone Inference API (multilingual-e5-large) and querying
Pinecone for the Top-K most relevant chunks.
"""

from __future__ import annotations

from typing import Any

import structlog
from pinecone import Pinecone

from app.config import get_settings

logger = structlog.get_logger()

MODEL_NAME = "multilingual-e5-large"


class RetrievalError(Exception):
    """Raised when query embedding or Pinecone search fails."""


class Retriever:
    """Service for searching the Pinecone vector database."""

    def __init__(self) -> None:
        """Initialize Pinecone client and connect to index."""
        settings = get_settings()

        logger.info("retriever_init", model=MODEL_NAME)
        
        try:
            self.pc = Pinecone(api_key=settings.pinecone_api_key)
            self.index = self.pc.Index(settings.pinecone_index_name)
        except Exception as e:
            logger.error("retriever_pinecone_connect_failed", error=str(e))
            raise RetrievalError(f"Failed to connect to Pinecone: {e}") from e

    def get_relevant_chunks(
        self, query: str, category: str | None = None, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant chunks for a given query.

        Args:
            query: The raw user query.
            category: Optional namespace filter (e.g., 'mca', 'gst').
            top_k: Number of chunks to retrieve.

        Returns:
            A list of chunk metadata dictionaries.

        Raises:
            RetrievalError: If embedding or Pinecone querying fails.
        """
        # 1. Embed the query using Pinecone Inference
        try:
            embed_response = self.pc.inference.embed(
                model=MODEL_NAME,
                inputs=[query],
                parameters={"input_type": "query"}
            )
            query_vector = embed_response[0]["values"]
        except Exception as e:
            logger.error("query_embedding_failed", error=str(e))
            raise RetrievalError(f"Failed to embed query: {e}") from e

        # 2. Query Pinecone
        try:
            query_response = self.index.query(
                vector=query_vector,
                top_k=top_k,
                namespace=category or "",
                include_metadata=True,
            )
        except Exception as e:
            logger.error(
                "pinecone_query_failed",
                error=str(e),
                category=category,
            )
            raise RetrievalError(f"Pinecone query failed: {e}") from e

        # 3. Extract and return metadata payload
        chunks = []
        for match in query_response.get("matches", []):
            if "metadata" in match:
                meta = match["metadata"]
                meta["_pinecone_score"] = match.get("score")
                chunks.append(meta)

        logger.info(
            "retriever_success",
            query_length=len(query),
            category=category,
            retrieved_count=len(chunks),
        )
        return chunks
