"""FastAPI application entry point.

Initializes the FastAPI application, registers middleware (CORS, Rate Limiting),
and defines lifespan events for database connection pooling.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.db.connection import close_pool, create_pool
from app.routers import chat, health
from app.config import get_settings

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for the FastAPI application."""
    logger.info("application_startup")
    await create_pool()
    yield
    logger.info("application_shutdown")
    await close_pool()


from app.limiter import limiter

app = FastAPI(
    title="India Business Registration Assistant",
    description="RAG-powered FAQ assistant for Indian startups and businesses.",
    version="0.1.0",
    lifespan=lifespan,
)

# Register SlowAPI
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(health.router)
app.include_router(chat.router)

# Mount Frontend Static Files (if available)
import os
if os.path.exists("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

# ── Routers ───────────────────────────────────────────────────────────────────
# Routers are registered here as they are implemented in later phases.
# Phase 5 will add: chat.py, health.py

# from app.routers import chat, health
# app.include_router(health.router)
# app.include_router(chat.router, prefix="/api")
