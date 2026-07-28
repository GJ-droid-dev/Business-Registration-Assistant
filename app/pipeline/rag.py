"""RAG Pipeline orchestration service.

Ties together PII guards, Intent classification, Retrieval, Reranking,
and the LLM generation step into a single cohesive pipeline.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import structlog
from groq import AsyncGroq

from app.config import get_settings
from app.db.connection import get_pool
from app.db.queries import log_query
from app.pipeline.guards import check_pii, OutputGuard
from app.pipeline.intent import IntentClassifier
from app.pipeline.prompts import QA_SYSTEM_PROMPT, format_context
from app.services.reranker import Reranker
from app.services.retriever import Retriever

logger = structlog.get_logger()


@dataclass
class RAGResponse:
    """The final response from the pipeline."""
    answer: str
    sources: list[str]


class RAGPipeline:
    """Main orchestrator for the RAG process."""

    def __init__(self) -> None:
        """Initialize all pipeline components."""
        settings = get_settings()
        self.groq_client = AsyncGroq(api_key=settings.groq_api_key)
        self.generation_model = settings.groq_primary_model
        
        self.intent_classifier = IntentClassifier()
        self.retriever = Retriever()
        self.reranker = Reranker()

    async def answer_query(self, query: str) -> RAGResponse:
        """Process a query through the full RAG pipeline.

        Args:
            query: The raw user query.

        Returns:
            A RAGResponse containing the answer and source URLs.
        """
        start_time = time.monotonic()
        query_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()
        
        pool = get_pool()
        
        # 1. PII Guards
        guard_res = check_pii(query)
        if not guard_res.is_safe:
            logger.warning("pii_detected", pii_type=guard_res.detected_pii_type)
            # Log the blocked query
            latency_ms = int((time.monotonic() - start_time) * 1000)
            await log_query(
                pool,
                query_hash=query_hash,
                classification="pii_detected",
                latency_ms=latency_ms,
                was_refused=True,
            )
            return RAGResponse(
                answer=f"I detected potentially sensitive information ({guard_res.detected_pii_type}). For your privacy, I cannot process this query.",
                sources=[],
            )

        # 2. Intent Classification
        intent = await self.intent_classifier.classify(query)
        
        if intent.classification == "out_of_scope":
            latency_ms = int((time.monotonic() - start_time) * 1000)
            await log_query(
                pool,
                query_hash=query_hash,
                classification="out_of_scope",
                latency_ms=latency_ms,
                was_refused=True,
            )
            return RAGResponse(
                answer="I can only assist with official business registration, compliance, and startup incorporation procedures in India. I cannot answer this question.",
                sources=[],
            )
            
        if intent.classification == "advisory":
            latency_ms = int((time.monotonic() - start_time) * 1000)
            await log_query(
                pool,
                query_hash=query_hash,
                classification="advisory",
                latency_ms=latency_ms,
                was_refused=True,
            )
            return RAGResponse(
                answer="I can provide procedural facts and official guidelines, but I am not authorized to provide financial, strategic, or legal advice.",
                sources=[],
            )

        # 3. Retrieval
        try:
            chunks = self.retriever.get_relevant_chunks(query, category=intent.category, top_k=5)
        except Exception as e:
            logger.error("rag_retrieval_failed", error=str(e))
            return RAGResponse(answer="I'm sorry, I encountered an error searching the official guidelines.", sources=[])
            
        if not chunks:
            latency_ms = int((time.monotonic() - start_time) * 1000)
            await log_query(
                pool,
                query_hash=query_hash,
                classification="factual",
                latency_ms=latency_ms,
                was_refused=True,
            )
            return RAGResponse(answer="I cannot answer this based on the official guidelines.", sources=[])

        # 4. Reranking
        try:
            reranked = self.reranker.rerank_chunks(query, chunks, top_n=3)
        except Exception as e:
            logger.error("rag_reranking_failed", error=str(e))
            return RAGResponse(answer="I'm sorry, I encountered an error processing the guidelines.", sources=[])
            
        top_score = reranked[0].get("_rerank_score") if reranked else None
        
        # 5. Generation
        context = format_context(reranked)
        system_prompt = QA_SYSTEM_PROMPT.format(context=context)
        
        try:
            logger.debug("calling_llm", context_length=len(context))
            response = await self.groq_client.chat.completions.create(
                model=self.generation_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                temperature=0.0,
                max_tokens=300,
            )
        except Exception as e:
            logger.error("llm_generation_failed", error=str(e))
            return RAGResponse(answer="I'm sorry, the language model encountered an error.", sources=[])

        answer = response.choices[0].message.content or "I cannot answer this based on the official guidelines."
        
        sources = list({c.get("source_url") for c in reranked if c.get("source_url")})
        
        # Apply Output Guard
        answer = OutputGuard.validate(answer, sources)

        was_refused = "I cannot answer this based on the official guidelines." in answer or "I am not authorized to provide financial" in answer

        # 6. Logging
        latency_ms = int((time.monotonic() - start_time) * 1000)
        await log_query(
            pool,
            query_hash=query_hash,
            classification="factual",
            latency_ms=latency_ms,
            retrieval_score=top_score,
            was_refused=was_refused,
        )
        
        logger.info("rag_pipeline_complete", latency_ms=latency_ms, found_answer=not was_refused)
        return RAGResponse(answer=answer.strip(), sources=sources)
