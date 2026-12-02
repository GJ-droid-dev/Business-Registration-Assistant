"""Zero-shot intent classification service.

Uses a lightweight LLM call to classify the user's intent and determine
the appropriate domain category for vector retrieval.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import structlog

from app.exceptions import BizRegError, GenerationError
from app.services.llm import LLMService

logger = structlog.get_logger()

# System prompt for intent classification. We mandate JSON output for
# deterministic parsing.
INTENT_SYSTEM_PROMPT = """You are a routing assistant for an Indian Business Registration AI.
Analyze the user's query and classify it.

You MUST respond with a raw JSON object containing exactly two keys: "classification" and "category".
Do NOT include markdown formatting, backticks, or any other text.

1. "classification": Must be exactly one of:
   - "factual": The user is asking for facts, procedures, forms, or definitions related to business registration.
   - "advisory": The user is asking for legal, financial, or strategic advice (e.g., "Which is better?", "Should I...", "What is the best way...").
   - "out_of_scope": The query is entirely unrelated to Indian business registration or startups.

2. "category": If classification is "factual", guess the domain namespace. Must be one of:
   - "mca" (Company/LLP incorporation, SPICe+)
   - "gst" (GST registration, returns, composition scheme)
   - "udyam" (MSME/Udyam registration)
   - "dpiit" (Startup India scheme)
   - "fssai" (Food licensing)
   - "iec" (Import/Export code)
   - "rbi" (FDI, foreign investment)
   - "state" (State-level shop & establishment)
   - "general" (Broad question covering multiple, or unknown)
   If classification is not "factual", set category to null.

Example output:
{"classification": "factual", "category": "mca"}
"""


@dataclass
class IntentResult:
    classification: str
    category: str | None


class IntentClassifierError(BizRegError):
    """Raised when intent classification fails or returns invalid format."""


class IntentClassifier:
    """Service to classify user intents via Groq."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        self.llm_service = llm_service or LLMService()
        self.client = self.llm_service.client

    async def classify(self, query: str) -> IntentResult:
        """Classify the user's query.

        Args:
            query: The raw user query.

        Returns:
            An IntentResult dataclass.

        Raises:
            IntentClassifierError: If the API fails or returns invalid JSON.
        """
        logger.debug("classifying_intent", query_length=len(query))

        try:
            content = await self.llm_service.complete(
                messages=[
                    {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0.0,
                max_tokens=50,
                response_format={"type": "json_object"},
            )
        except GenerationError as e:
            logger.error("intent_classification_api_failed", error=str(e))
            raise IntentClassifierError(f"Groq API call failed: {e}") from e

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as e:
            logger.error("intent_json_parse_failed", content=content)
            raise IntentClassifierError(f"Failed to parse LLM JSON: {e}") from e

        classification = parsed.get("classification")
        category = parsed.get("category")

        valid_classifications = {"factual", "advisory", "out_of_scope"}
        if classification not in valid_classifications:
            logger.warning("invalid_classification_value", val=classification)
            classification = "out_of_scope"  # safe fallback

        if category == "general":
            category = None

        logger.info(
            "intent_classified",
            classification=classification,
            category=category,
        )
        return IntentResult(classification=classification, category=category)
