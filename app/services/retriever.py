"""Vector database retrieval service.

Handles embedding user queries using BAAI/bge-large-en-v1.5 and querying
Pinecone for the Top-K most relevant chunks.
"""

from __future__ import annotations

from typing import Any

import structlog
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

from app.config import get_settings

logger = structlog.get_logger()

MODEL_NAME = "BAAI/bge-large-en-v1.5"
# BGE-specific prefix required for query embedding (not needed for passage embedding)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class RetrievalError(Exception):
    """Raised when query embedding or Pinecone search fails."""


class Retriever:
    """Service for searching the Pinecone vector database."""

    def __init__(self) -> None:
        """Initialize the embedding model and Pinecone client."""
        settings = get_settings()

        logger.info("retriever_init", model=MODEL_NAME)
        try:
            self.model = SentenceTransformer(MODEL_NAME)
        except Exception as e:
            logger.error("retriever_model_load_failed", error=str(e))
            raise RetrievalError(f"Failed to load embedding model: {e}") from e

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
                If None, searches across all namespaces if Pinecone allows,
                or we search the default namespace.
                NOTE: Pinecone queries are scoped to a single namespace. If
                category is None, it defaults to the empty namespace. In our
                ingestion, we strictly use categories as namespaces. If no
                category is provided, Pinecone cross-namespace search isn't
                natively supported in a single query call without specifying it.
                For MVP, if category is None, we'll assume we either query a
                global namespace or we must query all known namespaces.
                Since Phase 4 intent classification determines the category,
                category will typically be set. If None, we just query without
                namespace (which Pinecone treats as the default namespace).
            top_k: Number of chunks to retrieve.

        Returns:
            A list of chunk metadata dictionaries.

        Raises:
            RetrievalError: If embedding or Pinecone querying fails.
        """
        # 1. Embed the query with the BGE prefix
        prefixed_query = f"{QUERY_PREFIX}{query}"
        
        try:
            # sentence-transformers outputs a numpy array, convert to list of floats
            query_vector = self.model.encode(prefixed_query, convert_to_numpy=True).tolist()
        except Exception as e:
            logger.error("query_embedding_failed", error=str(e))
            raise RetrievalError(f"Failed to embed query: {e}") from e

        # 2. Query Pinecone
        try:
            # By default Pinecone query doesn't return metadata unless requested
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
                # Also inject the Pinecone score for auditing/debugging
                meta["_pinecone_score"] = match.get("score")
                chunks.append(meta)

        logger.info(
            "retriever_success",
            query_length=len(query),
            category=category,
            retrieved_count=len(chunks),
        )
        return chunks
