"""Application configuration loaded from environment variables.

All settings are defined here as a single source of truth. Access settings
via the `get_settings()` cached dependency. Never import os.environ directly
outside this module.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file.

    Required variables must be set before the application starts.
    Optional variables have sensible defaults defined here.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # ── Required: External service credentials ──────────────────────────────
    gemini_api_key: str = ""
    groq_api_key: str = ""
    pinecone_api_key: str
    pinecone_index_name: str = "biz-reg-india"
    neon_database_url: str  # Must include ?sslmode=require

    # ── Gemini LLM settings ─────────────────────────────────────────────────
    gemini_model: str = "gemini-3.8-flash"

    # ── Groq LLM settings (fallback / secondary provider) ───────────────────
    groq_primary_model: str = "qwen/qwen3.8-27b"
    groq_fallback_model: str = "openai/gpt-oss-20b"
    groq_temperature: float = 0.0
    groq_max_tokens: int = 150

    # ── Retrieval settings ───────────────────────────────────────────────────
    top_k: int = 5          # Pinecone Top-K candidates
    top_n_rerank: int = 3   # Chunks kept after cross-encoder reranking

    # ── Rate limiting ────────────────────────────────────────────────────────
    rate_limit_per_minute: int = 30  # Per-IP request cap (slowapi)

    # ── Optional: Observability ──────────────────────────────────────────────
    sentry_dsn: str = ""  # Empty string disables Sentry


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application Settings instance.

    Uses lru_cache so the .env file is parsed only once per process.
    In tests, call `get_settings.cache_clear()` before patching env vars.

    Returns:
        The singleton Settings instance.
    """
    return Settings()
