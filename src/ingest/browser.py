from __future__ import annotations

from urllib.parse import urlparse

from src.config import Settings, get_settings
from src.errors import CorpusError
from src.ingest.load import USER_AGENT, FetchedPage, build_fetched_page
from src.rag.types import CorpusEntry


def fetch_with_browser(
    entry: CorpusEntry,
    *,
    settings: Settings | None = None,
) -> FetchedPage:
    """Last-resort loader for JS-rendered pages.

    Exactly one navigation is performed. There is no click, no additional goto,
    and no link discovery of any kind.
    """
    config = settings if settings is not None else get_settings()
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise CorpusError(
            "Playwright is required for --browser-fallback. "
            "Install it with `pip install -r requirements-dev.txt && playwright install chromium`."
        ) from exc

    expected_host = urlparse(entry.url).hostname
    timeout_ms = int(config.fetch_timeout_s * 1000)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(user_agent=USER_AGENT)
            response = page.goto(
                entry.url, wait_until="networkidle", timeout=timeout_ms
            )
            html = page.content()
            final_url = page.url
        finally:
            browser.close()

    if response is None or response.status != 200:
        raise CorpusError(f"Entry {entry.slug}: browser load did not return HTTP 200")
    if urlparse(final_url).hostname != expected_host:
        raise CorpusError(
            f"Entry {entry.slug}: browser navigation left the locked host"
        )

    return build_fetched_page(entry, html, response.status, final_url)
