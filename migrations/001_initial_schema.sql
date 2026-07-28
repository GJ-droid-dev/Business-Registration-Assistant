-- Migration: 001_initial_schema.sql
-- Description: Creates the four core tables for the biz-reg-india application.
--
-- Tables:
--   sources       — Registry of all curated government source URLs
--   chunks        — Pinecone vector metadata mirror for audit/debugging
--   scrape_alerts — Broken URLs and content-change notifications
--   query_logs    — Anonymized analytics (no raw queries stored)
--
-- Run this migration once against the Neon Postgres instance:
--   psql $NEON_DATABASE_URL -f migrations/001_initial_schema.sql


-- ── sources ────────────────────────────────────────────────────────────────
-- Tracks every curated government URL: title, category, scrape timestamps,
-- and a SHA-256 hash of the cleaned content for change detection.
CREATE TABLE IF NOT EXISTS sources (
    id            SERIAL PRIMARY KEY,
    url           TEXT UNIQUE NOT NULL,
    title         TEXT NOT NULL,
    category      TEXT NOT NULL,           -- e.g. 'gst', 'mca', 'fssai'
    last_scraped  TIMESTAMPTZ,
    content_hash  TEXT,                    -- SHA-256 of cleaned content
    is_active     BOOLEAN DEFAULT TRUE,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- Index: fast lookup by category for namespace-scoped queries
CREATE INDEX IF NOT EXISTS idx_sources_category
    ON sources (category);

-- Index: fast lookup of active sources for daily refresh
CREATE INDEX IF NOT EXISTS idx_sources_is_active
    ON sources (is_active);


-- ── chunks ─────────────────────────────────────────────────────────────────
-- Mirrors Pinecone vector metadata in Postgres.
-- The primary key matches the deterministic Pinecone vector ID: {source_id}_{chunk_index}.
CREATE TABLE IF NOT EXISTS chunks (
    id            TEXT PRIMARY KEY,        -- Pinecone vector ID e.g. '14_3'
    source_id     INTEGER NOT NULL REFERENCES sources (id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    heading       TEXT,                    -- Section heading from the source page
    token_count   INTEGER,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- Index: retrieve all chunks belonging to a source
CREATE INDEX IF NOT EXISTS idx_chunks_source_id
    ON chunks (source_id);


-- ── scrape_alerts ──────────────────────────────────────────────────────────
-- Records scraping failures and significant content changes for manual review.
CREATE TABLE IF NOT EXISTS scrape_alerts (
    id            SERIAL PRIMARY KEY,
    source_id     INTEGER REFERENCES sources (id) ON DELETE SET NULL,
    alert_type    TEXT NOT NULL,           -- 'broken_url' | 'content_changed' | 'parse_error'
    details       TEXT,
    resolved      BOOLEAN DEFAULT FALSE,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- Index: unresolved alerts dashboard
CREATE INDEX IF NOT EXISTS idx_scrape_alerts_resolved
    ON scrape_alerts (resolved);


-- ── query_logs ─────────────────────────────────────────────────────────────
-- Anonymised query analytics. Raw query text is NEVER stored — only its
-- SHA-256 hash. No PII is logged at any stage.
CREATE TABLE IF NOT EXISTS query_logs (
    id               SERIAL PRIMARY KEY,
    query_hash       TEXT NOT NULL,        -- SHA-256 of the raw query
    classification   TEXT NOT NULL,        -- 'factual' | 'advisory' | 'out_of_scope' | 'pii_detected'
    latency_ms       INTEGER,
    retrieval_score  FLOAT,                -- Top-1 chunk cosine similarity score
    was_refused      BOOLEAN DEFAULT FALSE,
    created_at       TIMESTAMPTZ DEFAULT NOW()
);

-- Index: aggregate analytics by classification
CREATE INDEX IF NOT EXISTS idx_query_logs_classification
    ON query_logs (classification);

-- Index: time-series analytics
CREATE INDEX IF NOT EXISTS idx_query_logs_created_at
    ON query_logs (created_at);
