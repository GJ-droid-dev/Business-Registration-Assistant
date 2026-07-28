"""Web scraper for fetching HTML content from official government portals.

Supports both static scraping (via requests) and dynamic scraping (via
Playwright) for JS-rendered pages like MCA and DGFT.
"""

from __future__ import annotations

import asyncio
from typing import Optional

import requests
import structlog
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright
from requests.exceptions import RequestException

logger = structlog.get_logger()

# Polite scraping headers
HEADERS = {
    "User-Agent": "BizRegIndia-Bot/1.0 (+https://biz-reg-india.fly.dev/about)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

# Timeout for all requests
TIMEOUT_SECONDS = 30


class ScrapeError(Exception):
    """Base exception for scraping failures."""


def scrape_static(url: str) -> str:
    """Fetch HTML content using standard HTTP requests.

    Args:
        url: The URL to scrape.

    Returns:
        The raw HTML string.

    Raises:
        ScrapeError: If the request fails or returns a non-200 status.
    """
    logger.debug("scraping_static", url=url)
    try:
        response = requests.get(
            url, headers=HEADERS, timeout=TIMEOUT_SECONDS, allow_redirects=True
        )
        response.raise_for_status()
        
        # Explicitly set encoding to utf-8 if we suspect it might be wrong, 
        # though requests usually guesses correctly based on headers.
        if response.encoding and response.encoding.lower() != "utf-8":
            response.encoding = "utf-8"
            
        return response.text
    except RequestException as e:
        logger.error("static_scrape_failed", url=url, error=str(e))
        raise ScrapeError(f"Static scrape failed for {url}: {e}") from e


async def scrape_dynamic(url: str) -> str:
    """Fetch HTML content from JS-rendered pages using Playwright.

    Args:
        url: The URL to scrape.

    Returns:
        The raw HTML string after JS execution.

    Raises:
        ScrapeError: If navigation fails or times out.
    """
    logger.debug("scraping_dynamic", url=url)
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent=HEADERS["User-Agent"],
                ignore_https_errors=True,  # Some gov sites have iffy SSL chains
            )
            page = await context.new_page()
            
            # networkidle ensures most JS has finished loading
            await page.goto(
                url, wait_until="networkidle", timeout=TIMEOUT_SECONDS * 1000
            )
            html = await page.content()
            await browser.close()
            return html
    except PlaywrightError as e:
        logger.error("dynamic_scrape_failed", url=url, error=str(e))
        raise ScrapeError(f"Dynamic scrape failed for {url}: {e}") from e


async def fetch_html(url: str, scrape_method: str) -> str:
    """Fetch HTML using the specified method.

    Args:
        url: The URL to scrape.
        scrape_method: Either 'static' or 'js'.

    Returns:
        The raw HTML string.

    Raises:
        ScrapeError: If fetching fails.
        ValueError: If an unknown scrape_method is provided.
    """
    if scrape_method == "static":
        # requests is synchronous, so we run it in a thread pool to avoid
        # blocking the asyncio event loop.
        return await asyncio.to_thread(scrape_static, url)
    elif scrape_method == "js":
        return await scrape_dynamic(url)
    else:
        raise ValueError(
            f"Unknown scrape_method {scrape_method!r} for URL {url}. "
            "Must be 'static' or 'js'."
        )
