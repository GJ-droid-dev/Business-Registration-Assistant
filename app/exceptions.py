"""Custom exception hierarchy for the biz-reg-india application.

All application-specific exceptions derive from BizRegError so callers
can catch either the base class (broad) or a specific subclass (precise).
"""

from __future__ import annotations


class BizRegError(Exception):
    """Base exception for all application errors."""


class PIIDetectedError(BizRegError):
    """Raised when PII is found in user input.

    The input must be rejected before any further processing, logging,
    or API calls. Never include the raw input text in this exception.
    """


class AdvisoryQueryError(BizRegError):
    """Raised when the query is classified as advisory or opinion-based.

    The pipeline short-circuits and returns a polite refusal with an
    educational link relevant to the query topic.
    """


class OutOfScopeError(BizRegError):
    """Raised when the query falls outside the domain of this assistant."""


class RetrievalError(BizRegError):
    """Raised when a Pinecone query fails or times out."""


class GenerationError(BizRegError):
    """Raised when all Groq API calls fail (primary + fallback)."""


class SourceNotFoundError(BizRegError):
    """Raised when a cited URL is not present in the Neon sources table."""
