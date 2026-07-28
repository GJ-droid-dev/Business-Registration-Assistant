"""Content extraction and cleaning for scraped HTML.

Uses trafilatura to extract the main content body, stripping navigation,
footers, sidebars, and ads. Also normalizes whitespace.
"""

from __future__ import annotations

import re

import structlog
from trafilatura import extract

logger = structlog.get_logger()


class CleanError(Exception):
    """Raised when content extraction fails or yields empty text."""


def clean_html(raw_html: str, url: str) -> str:
    """Extract main content from raw HTML and normalize it.

    Args:
        raw_html: The raw HTML string fetched from the scraper.
        url: The source URL (used for logging and hints by trafilatura).

    Returns:
        The cleaned, normalized text content.

    Raises:
        CleanError: If no meaningful content could be extracted.
    """
    if not raw_html or not raw_html.strip():
        raise CleanError(f"Raw HTML is empty for {url}")

    # Extract text using trafilatura with generous settings to ensure we
    # capture tables and lists, which are common in government docs.
    # We include links and formatting to help preserve structure.
    text = extract(
        raw_html,
        url=url,
        include_links=False,
        include_images=False,
        include_tables=True,
        include_comments=False,
        favor_recall=True,  # Prefer extracting more over precision
    )

    if not text:
        logger.warning("trafilatura_extraction_failed", url=url)
        raise CleanError(f"Failed to extract content from {url}")

    # Normalize whitespace: replace multiple newlines with a single newline,
    # and multiple spaces with a single space, but preserve paragraph breaks.
    normalized = _normalize_whitespace(text)

    if len(normalized) < 100:
        logger.warning(
            "extracted_content_too_short", url=url, length=len(normalized)
        )
        raise CleanError(
            f"Extracted content too short (<100 chars) for {url}. "
            "It might be a CAPTCHA or error page."
        )

    return normalized


def _normalize_whitespace(text: str) -> str:
    """Normalize whitespace while preserving logical paragraphs."""
    # Replace carriage returns
    text = text.replace("\r", "")
    # Reduce 3+ newlines to 2 newlines (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Reduce multiple spaces/tabs (but not newlines) to a single space
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()
