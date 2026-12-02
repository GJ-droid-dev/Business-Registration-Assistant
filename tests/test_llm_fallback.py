"""Regression tests for Groq model configuration, fallback, and error handling."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from groq import NotFoundError

from app.config import Settings, get_settings
from app.exceptions import GenerationError
from app.main import app
from app.pipeline.intent import IntentClassifier, IntentClassifierError
from app.pipeline.rag import RAGPipeline, RAGResponse
from app.services.llm import LLMService


def _make_not_found_error(model: str) -> NotFoundError:
    """Create a synthetic Groq 404 NotFoundError for unit tests."""
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(404, request=request)
    return NotFoundError(
        message=f"The model `{model}` does not exist.",
        response=response,
        body={"error": {"code": "model_not_found"}},
    )


def _make_completion(content: str, total_tokens: int = 25) -> SimpleNamespace:
    """Create a minimal mock Groq chat completion response."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(total_tokens=total_tokens),
    )


def test_settings_default_models_are_active(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default LLM settings should support Gemini 3.8 Flash and active Groq models."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("NEON_DATABASE_URL", "postgresql://user:pass@localhost/db?sslmode=require")
    get_settings.cache_clear()
    try:
        settings = Settings(_env_file=None)
        assert settings.gemini_model == "gemini-3.8-flash"
        assert settings.groq_api_key == ""
        assert settings.groq_primary_model == "qwen/qwen3.8-27b"
        assert settings.groq_fallback_model == "openai/gpt-oss-20b"
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_complete_uses_gemini_3_8_flash_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLMService.complete should call gemini-3.8-flash first when GEMINI_API_KEY is set."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("NEON_DATABASE_URL", "postgresql://user:pass@localhost/db?sslmode=require")
    get_settings.cache_clear()

    mock_gen = AsyncMock(
        return_value=SimpleNamespace(
            text='{"classification": "factual", "category": "udyam"}',
            usage_metadata=SimpleNamespace(total_token_count=42),
        )
    )
    mock_gemini = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=mock_gen)))

    try:
        service = LLMService(gemini_client=mock_gemini)  # type: ignore[arg-type]
        result = await service.complete(
            messages=[
                {"role": "system", "content": "Return JSON."},
                {"role": "user", "content": "how to register for MSME"},
            ],
            max_tokens=50,
            response_format={"type": "json_object"},
        )
        assert '"classification": "factual"' in result
        assert mock_gen.await_count == 1
        call_kwargs = mock_gen.await_args.kwargs
        assert call_kwargs["model"] == "gemini-3.8-flash"
        assert call_kwargs["contents"] == "how to register for MSME"
        cfg = call_kwargs["config"]
        assert cfg.system_instruction == "Return JSON."
        assert cfg.response_mime_type == "application/json"
        assert cfg.max_output_tokens == 200
        assert cfg.thinking_config.thinking_level == genai_types.ThinkingLevel.MINIMAL
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_complete_gemini_failure_falls_back_to_groq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLMService.complete should fall back to Groq if Gemini raises an API error."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("NEON_DATABASE_URL", "postgresql://user:pass@localhost/db?sslmode=require")
    get_settings.cache_clear()

    mock_gen = AsyncMock(
        side_effect=genai_errors.APIError(503, {"error": {"message": "Service unavailable"}})
    )
    mock_gemini = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=mock_gen)))

    mock_groq_create = AsyncMock(
        return_value=_make_completion("Fallback Groq answer.")
    )
    mock_groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_groq_create)))

    try:
        service = LLMService(client=mock_groq, gemini_client=mock_gemini)  # type: ignore[arg-type]
        result = await service.complete(
            messages=[{"role": "user", "content": "What is SPICe+?"}],
        )
        assert result == "Fallback Groq answer."
        assert mock_gen.await_count == 1
        assert mock_groq_create.await_count == 1
        assert mock_groq_create.await_args.kwargs["model"] == "qwen/qwen3.8-27b"
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_complete_no_api_keys_raises_generation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLMService.complete should fail clearly when neither API key is configured."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("NEON_DATABASE_URL", "postgresql://user:pass@localhost/db?sslmode=require")
    get_settings.cache_clear()

    try:
        with patch("app.services.llm.get_settings", return_value=Settings(_env_file=None)):
            service = LLMService()
        with pytest.raises(GenerationError, match="No LLM API key configured"):
            await service.complete(messages=[{"role": "user", "content": "hello"}])
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_complete_primary_model_not_found_falls_back_to_secondary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLMService.complete should retry with fallback model when primary fails."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("NEON_DATABASE_URL", "postgresql://user:pass@localhost/db?sslmode=require")
    get_settings.cache_clear()

    mock_create = AsyncMock(
        side_effect=[
            _make_not_found_error("qwen/qwen3.8-27b"),
            _make_completion('{"classification": "factual", "category": "udyam"}'),
        ]
    )
    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))

    try:
        service = LLMService(client=mock_client)  # type: ignore[arg-type]
        result = await service.complete(
            messages=[{"role": "user", "content": "how to register for MSME"}],
            max_tokens=50,
            response_format={"type": "json_object"},
        )
        assert '"classification": "factual"' in result
        assert mock_create.await_count == 2

        fallback_kwargs = mock_create.await_args_list[1].kwargs
        assert fallback_kwargs["model"] == "openai/gpt-oss-20b"
        assert fallback_kwargs["reasoning_effort"] == "low"
        assert fallback_kwargs["max_tokens"] == 200
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_complete_all_models_fail_raises_generation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLMService.complete should raise GenerationError if both models fail."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("NEON_DATABASE_URL", "postgresql://user:pass@localhost/db?sslmode=require")
    get_settings.cache_clear()

    mock_create = AsyncMock(
        side_effect=[
            _make_not_found_error("qwen/qwen3.8-27b"),
            _make_not_found_error("openai/gpt-oss-20b"),
        ]
    )
    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))

    try:
        service = LLMService(client=mock_client)  # type: ignore[arg-type]
        with pytest.raises(GenerationError):
            await service.complete(messages=[{"role": "user", "content": "hello"}])
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_classify_primary_fails_falls_back_returns_intent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IntentClassifier should succeed via fallback model when primary fails."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("NEON_DATABASE_URL", "postgresql://user:pass@localhost/db?sslmode=require")
    get_settings.cache_clear()

    mock_create = AsyncMock(
        side_effect=[
            _make_not_found_error("qwen/qwen3.8-27b"),
            _make_completion('{"classification": "factual", "category": "udyam"}'),
        ]
    )
    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))

    try:
        classifier = IntentClassifier(llm_service=LLMService(client=mock_client))  # type: ignore[arg-type]
        intent = await classifier.classify("how to register for MSME")
        assert intent.classification == "factual"
        assert intent.category == "udyam"
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_answer_query_intent_failure_returns_error_response() -> None:
    """RAGPipeline.answer_query should return an error RAGResponse instead of crashing."""
    pipeline = object.__new__(RAGPipeline)
    pipeline.intent_classifier = MagicMock()
    pipeline.intent_classifier.classify = AsyncMock(
        side_effect=IntentClassifierError("Groq API call failed")
    )

    with patch("app.pipeline.rag.get_pool", return_value=MagicMock()):
        res = await pipeline.answer_query("how to register for MSME")

    assert res.is_error is True
    assert res.sources == []
    assert "temporarily unavailable" in res.answer


def test_chat_endpoint_pipeline_error_returns_structured_503() -> None:
    """POST /api/chat should return structured JSON error when pipeline flags is_error."""
    mock_pipeline = MagicMock()
    mock_pipeline.answer_query = AsyncMock(
        return_value=RAGResponse(
            answer="I'm sorry, the language model is temporarily unavailable. Please try again shortly.",
            sources=[],
            is_error=True,
        )
    )

    with patch("app.routers.chat.get_pipeline", return_value=mock_pipeline):
        client = TestClient(app)
        response = client.post("/api/chat", json={"query": "how to register for MSME"})

    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "error"
    assert data["classification"] == "error"
    assert "temporarily unavailable" in data["answer"]
