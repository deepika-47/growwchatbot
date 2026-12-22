from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import httpx
from selectolax.parser import HTMLParser

from src.config import Settings, get_settings
from src.errors import CorpusError
from src.rag.types import CorpusEntry

DEFAULT_RAW_DIR = Path("data/raw")
USER_AGENT = "Mozilla/5.0 (compatible; GrowwMFFAQ/1.0; demo)"
BACKOFF_BASE_S = 0.05
MIN_HTML_CHARS = 500


@dataclass(frozen=True)
class FetchedPage:
    entry: CorpusEntry
    html: str
    status: int
    fetched_at: str
    content_hash: str
    size_bytes: int
    final_url: str


@dataclass(frozen=True)
class Snapshot:
    html_path: Path
    meta_path: Path


class CrossHostRedirect(CorpusError):
    """A redirect left the locked host. This is fatal, not retryable."""


def visible_text_length(html: str) -> int:
    """Approximate rendered text length, used only to decide on browser fallback.

    This never looks at href attributes and performs no link discovery.
    """
    tree = HTMLParser(html)
    for node in tree.css("script, style, noscript"):
        node.decompose()
    text = tree.body.text() if tree.body is not None else tree.text()
    return len(" ".join(text.split()))


def build_fetched_page(
    entry: CorpusEntry,
    html: str,
    status: int,
    final_url: str,
) -> FetchedPage:
    """Create the metadata record shared by HTTP and browser loading.

    Both the hash and the byte count are derived from one UTF-8 encoding of
    ``html`` so the sidecar always describes the exact bytes we snapshot.
    """
    if len(html.strip()) < MIN_HTML_CHARS:
        raise CorpusError(
            f"Entry {entry.slug}: response body is too short to be a page"
        )
    expected_host = urlparse(entry.url).hostname
    if urlparse(final_url).hostname != expected_host:
        raise CrossHostRedirect(f"Entry {entry.slug}: final URL left the locked host")
    encoded = html.encode("utf-8")
    return FetchedPage(
        entry=entry,
        html=html,
        status=status,
        fetched_at=date.today().isoformat(),
        content_hash="sha256:" + hashlib.sha256(encoded).hexdigest(),
        size_bytes=len(encoded),
        final_url=final_url,
    )


def fetch(entry: CorpusEntry, *, settings: Settings | None = None) -> FetchedPage:
    """Fetch one locked URL and return its raw HTML with provenance metadata.

    There is deliberately no crawl function and no href parsing in this module:
    ingestion touches exactly the URLs in corpus.yaml, nothing they link to.
    """
    config = settings if settings is not None else get_settings()
    expected_host = urlparse(entry.url).hostname
    if expected_host is None:
        raise CorpusError(f"Entry {entry.slug}: URL has no host")

    def check_hop(response: httpx.Response) -> None:
        if response.url.host != expected_host:
            raise CrossHostRedirect(
                f"Entry {entry.slug}: redirect left the locked host at {response.url}"
            )

    attempts = config.fetch_retries + 1
    last_error: CorpusError | None = None

    for attempt in range(attempts):
        try:
            with httpx.Client(
                follow_redirects=True,
                timeout=config.fetch_timeout_s,
                event_hooks={"response": [check_hop]},
            ) as client:
                response = client.get(entry.url, headers={"User-Agent": USER_AGENT})

            if response.status_code != 200:
                raise CorpusError(
                    f"Entry {entry.slug}: HTTP {response.status_code} after {attempt + 1} attempt(s)"
                )
            content_type = response.headers.get("content-type", "").lower()
            if "html" not in content_type:
                raise CorpusError(
                    f"Entry {entry.slug}: unexpected content type {content_type!r}"
                )
            return build_fetched_page(
                entry,
                response.text,
                response.status_code,
                str(response.url),
            )
        except CrossHostRedirect:
            raise
        except (CorpusError, httpx.HTTPError) as exc:
            last_error = exc if isinstance(exc, CorpusError) else CorpusError(str(exc))
            if attempt + 1 < attempts:
                time.sleep(BACKOFF_BASE_S * (2**attempt))

    raise (
        last_error
        if last_error is not None
        else CorpusError(f"Entry {entry.slug}: fetch failed")
    )


def snapshot(
    page: FetchedPage,
    out_dir: str | Path = DEFAULT_RAW_DIR,
) -> Snapshot:
    """Persist raw HTML and a small JSON provenance sidecar."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    html_path = directory / f"{page.entry.slug}.html"
    meta_path = directory / f"{page.entry.slug}.meta.json"

    # write_bytes avoids platform newline translation: the file must hash to
    # exactly the value recorded in the sidecar on every OS.
    html_path.write_bytes(page.html.encode("utf-8"))
    meta = {
        "url": page.entry.url,
        "fetched_at": page.fetched_at,
        "status": page.status,
        "content_hash": page.content_hash,
        "bytes": page.size_bytes,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return Snapshot(html_path=html_path, meta_path=meta_path)
