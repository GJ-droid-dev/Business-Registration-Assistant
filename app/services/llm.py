"""LLM generation service supporting Gemini 3.8 Flash and Groq fallback.

Uses Google Gemini (``gemini-3.8-flash``) as the primary provider when
``GEMINI_API_KEY`` is configured, with automatic fallback to Groq models when
``GROQ_API_KEY`` is configured.
"""

from __future__ import annotations

import time
from typing import Any

import structlog
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from groq import AsyncGroq, GroqError

from app.config import get_settings
from app.exceptions import GenerationError

logger = structlog.get_logger()


class LLMService:
    """Async multi-provider LLM client with primary-to-fallback retry."""

    def __init__(
        self,
        client: AsyncGroq | None = None,
        gemini_client: genai.Client | None = None,
    ) -> None:
        """Initialize provider clients and model configuration.

        Args:
            client: Optional pre-configured AsyncGroq instance (useful in tests).
            gemini_client: Optional pre-configured google.genai.Client (useful in tests).
        """
        settings = get_settings()
        self.gemini_client: genai.Client | None = gemini_client or (
            genai.Client(api_key=settings.gemini_api_key)
            if settings.gemini_api_key
            else None
        )
        self.groq_client: AsyncGroq | None = client or (
            AsyncGroq(api_key=settings.groq_api_key) if settings.groq_api_key else None
        )
        # Keep `.client` attribute for callers that expect the AsyncGroq reference.
        self.client = self.groq_client

        self.gemini_model = settings.gemini_model
        self.primary_model = settings.groq_primary_model
        self.fallback_model = settings.groq_fallback_model
        self.default_temperature = settings.groq_temperature
        self.default_max_tokens = settings.groq_max_tokens

    def _model_candidates(self) -> list[tuple[str, str]]:
        """Return ordered ``(provider, model)`` pairs to attempt."""
        candidates: list[tuple[str, str]] = []
        if self.gemini_client is not None and self.gemini_model:
            candidates.append(("gemini", self.gemini_model))

        if self.groq_client is not None:
            groq_models = [self.primary_model]
            if self.fallback_model and self.fallback_model != self.primary_model:
                groq_models.append(self.fallback_model)
            for model in groq_models:
                candidates.append(("groq", model))
        return candidates

    @staticmethod
    def _build_groq_kwargs(
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, str] | None,
    ) -> dict[str, Any]:
        """Build model-appropriate parameters for Groq chat completions."""
        effective_max_tokens = max_tokens
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        # Reasoning models spend completion tokens on internal thoughts before
        # emitting final text, so give them low reasoning effort and headroom.
        if "gpt-oss" in model:
            kwargs["reasoning_effort"] = "low"
            effective_max_tokens = max(max_tokens, 200)

        kwargs["max_tokens"] = effective_max_tokens
        return kwargs

    @staticmethod
    def _build_gemini_payload(
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, str] | None,
    ) -> tuple[str, genai_types.GenerateContentConfig]:
        """Convert chat messages into Gemini contents and GenerateContentConfig."""
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        user_parts = [m["content"] for m in messages if m.get("role") != "system"]
        contents = "\n\n".join(user_parts)
        system_instruction = "\n\n".join(system_parts) if system_parts else None

        # Ensure sufficient token budget if the Gemini 3 model uses minimal thinking.
        effective_max_tokens = max(max_tokens, 200) if "gemini-3" in model else max_tokens
        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": effective_max_tokens,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if response_format and response_format.get("type") == "json_object":
            config_kwargs["response_mime_type"] = "application/json"
        if "gemini-3" in model:
            config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                thinking_level=genai_types.ThinkingLevel.MINIMAL
            )

        return contents, genai_types.GenerateContentConfig(**config_kwargs)

    async def _call_gemini(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, str] | None,
    ) -> tuple[str, int | None]:
        """Execute a Gemini generate_content call and return ``(text, total_tokens)``."""
        assert self.gemini_client is not None
        contents, config = self._build_gemini_payload(
            model, messages, temperature, max_tokens, response_format
        )
        response = await self.gemini_client.aio.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        text = getattr(response, "text", None)
        if not text:
            raise GenerationError(f"Empty completion from model '{model}'.")
        usage = getattr(response, "usage_metadata", None)
        tokens_used = getattr(usage, "total_token_count", None) if usage else None
        return text, tokens_used

    async def _call_groq(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, str] | None,
    ) -> tuple[str, int | None]:
        """Execute a Groq chat completion call and return ``(text, total_tokens)``."""
        assert self.groq_client is not None
        kwargs = self._build_groq_kwargs(
            model, messages, temperature, max_tokens, response_format
        )
        response = await self.groq_client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise GenerationError(f"Empty completion from model '{model}'.")
        tokens_used = response.usage.total_tokens if response.usage else None
        return content, tokens_used

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, str] | None = None,
    ) -> str:
        """Generate a completion, falling back across configured providers/models.

        Args:
            messages: Chat messages in OpenAI/Groq format.
            temperature: Optional override for sampling temperature.
            max_tokens: Optional override for max completion tokens.
            response_format: Optional response format (e.g. ``{"type": "json_object"}``).

        Returns:
            The non-empty assistant message content string.

        Raises:
            GenerationError: If no provider is configured or all candidates fail.
        """
        candidates = self._model_candidates()
        if not candidates:
            raise GenerationError(
                "No LLM API key configured (set GEMINI_API_KEY or GROQ_API_KEY)."
            )

        temp = self.default_temperature if temperature is None else temperature
        tokens = self.default_max_tokens if max_tokens is None else max_tokens
        last_error: Exception | None = None

        for idx, (provider, model) in enumerate(candidates):
            is_fallback = idx > 0
            start_time = time.monotonic()
            try:
                if provider == "gemini":
                    content, tokens_used = await self._call_gemini(
                        model, messages, temp, tokens, response_format
                    )
                else:
                    content, tokens_used = await self._call_groq(
                        model, messages, temp, tokens, response_format
                    )

                latency_ms = int((time.monotonic() - start_time) * 1000)
                logger.info(
                    "llm_call",
                    provider=provider,
                    model=model,
                    latency_ms=latency_ms,
                    tokens_used=tokens_used,
                    is_fallback=is_fallback,
                )
                return content
            except (genai_errors.APIError, GroqError, GenerationError) as exc:
                last_error = exc
                latency_ms = int((time.monotonic() - start_time) * 1000)
                logger.warning(
                    "llm_model_failed",
                    provider=provider,
                    model=model,
                    latency_ms=latency_ms,
                    is_fallback=is_fallback,
                    error=str(exc),
                )

        raise GenerationError(f"All LLM models failed: {last_error}") from last_error
