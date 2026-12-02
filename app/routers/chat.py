"""Chat API router."""

from __future__ import annotations

from datetime import datetime, timezone

import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.exceptions import BizRegError
from app.limiter import limiter
from app.models import ChatRequest, ChatResponse
from app.pipeline.rag import RAGPipeline

logger = structlog.get_logger()
router = APIRouter(tags=["chat"])

# Singleton pipeline instance
_pipeline: RAGPipeline | None = None

def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


@router.post("/api/chat", response_model=ChatResponse)
@limiter.limit("30/minute")
async def chat_endpoint(request: Request, body: ChatRequest) -> ChatResponse:
    """Main chat endpoint.
    
    Takes a user query, processes it through the RAG pipeline, and returns
    the generated answer along with the source citation.
    """
    pipeline = get_pipeline()
    
    try:
        rag_res = await pipeline.answer_query(body.query)
    except (BizRegError, Exception) as e:
        logger.error("api_chat_pipeline_failed", error=str(e))
        error_body = ChatResponse(
            status="error",
            answer="An internal error occurred while processing your query. Please try again shortly.",
            classification="error",
        )
        return JSONResponse(status_code=500, content=error_body.model_dump())

    if rag_res.is_error:
        error_body = ChatResponse(
            status="error",
            answer=rag_res.answer,
            classification="error",
        )
        return JSONResponse(status_code=503, content=error_body.model_dump())
        
    # Map pipeline responses to API model
    if "I detected potentially sensitive information" in rag_res.answer:
        return ChatResponse(
            status="rejected",
            answer=rag_res.answer,
            classification="pii_detected"
        )
        
    if "I can provide procedural facts and official guidelines, but I am not authorized to provide financial, strategic, or legal advice" in rag_res.answer:
        return ChatResponse(
            status="refused",
            answer=rag_res.answer,
            classification="advisory",
            educational_link="https://www.startupindia.gov.in/"
        )
        
    if "I can only assist with official business registration" in rag_res.answer:
        return ChatResponse(
            status="refused",
            answer=rag_res.answer,
            classification="out_of_scope"
        )
        
    # Success scenario
    source = rag_res.sources[0] if rag_res.sources else None
    
    last_updated = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    if source:
        from app.db.connection import get_pool
        from app.db.queries import get_source_by_url
        pool = get_pool()
        source_record = await get_source_by_url(pool, source)
        if source_record and source_record.get("last_scraped"):
            last_updated = source_record["last_scraped"].strftime("%Y-%m-%d")

    return ChatResponse(
        status="success",
        answer=rag_res.answer,
        source_url=source,
        last_updated=last_updated,
        classification="factual"
    )
