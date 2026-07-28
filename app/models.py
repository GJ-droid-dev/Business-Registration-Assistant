"""Pydantic schemas for the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Incoming user query."""
    query: str = Field(..., max_length=1000, description="The user's question.")


class ChatResponse(BaseModel):
    """Response from the RAG Pipeline."""
    status: Literal["success", "refused", "rejected", "error"]
    answer: str
    source_url: str | None = None
    last_updated: str | None = None
    classification: str | None = None
    educational_link: str | None = None
