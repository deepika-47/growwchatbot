from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import httpx
import pytest
import respx

from src.cli.load import main as load_main
from src.config import Settings
from src.errors import CorpusError
from src.ingest.corpus import load_corpus
from src.ingest.load import (
    MIN_HTML_CHARS,
    FetchedPage,
    build_fetched_page,
    fetch,
    snapshot,
)
from src.rag.types import CorpusEntry

CONTENT_TYPE = {"content-type": "text/html; charset=utf-8"}


def _settings(retries: int = 0) -> Settings:
    return Settings(groq_api_key="test-key", _env_file=None, fetch_retries=retries)


def _html(*, with_link: bool) -> str:
    body = "<p>HDFC scheme details, expense ratio and exit load.</p>" * 30
    if with_link:
        body += '<a href="https://outside.example/related-fund">Related fund</a>'
    return f"<html><body>{body}</body></html>"


@pytest.fixture
def entries() -> tuple[CorpusEntry, ...]:
    return load_corpus()


def test_five_entries_produce_exactly_five_requests(
    entries: tuple[CorpusEntry, ...],
) -> None:
    with respx.mock(assert_all_called=False) as mock:
        for entry in entries:
            mock.get(entry.url).mock(
                return_value=httpx.Response(
                    200, text=_html(with_link=True), headers=CONTENT_TYPE
                )
            )
        pages = [fetch(entry, settings=_settings()) for entry in entries]
        assert len(mock.calls) == 5
        assert all(
            "outside.example" not in str(call.request.url) for call in mock.calls
        )
    assert len(pages) == 5


def test_non_200_aborts_with_corpus_error(entries: tuple[CorpusEntry, ...]) -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(entries[0].url).mock(return_value=httpx.Response(404))
        with pytest.raises(CorpusError, match="HTTP 404"):
            fetch(entries[0], settings=_settings())
        assert len(mock.calls) == 1


def test_cross_host_redirect_aborts_without_retry(
    entries: tuple[CorpusEntry, ...],
) -> None:
    outside = "https://outside.example/redirected"
    with respx.mock(assert_all_called=False) as mock:
        mock.get(entries[0].url).mock(
            return_value=httpx.Response(302, headers={"location": outside})
        )
        mock.get(outside).mock(
            return_value=httpx.Response(
                200, text=_html(with_link=False), headers=CONTENT_TYPE
            )
        )
        with pytest.raises(CorpusError, match="left the locked host"):
            fetch(entries[0], settings=_settings(retries=2))
        assert len(mock.calls) == 2


def test_html_with_no_links_still_succeeds(entries: tuple[CorpusEntry, ...]) -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(entries[0].url).mock(
            return_value=httpx.Response(
                200, text=_html(with_link=False), headers=CONTENT_TYPE
            )
        )
        page = fetch(entries[0], settings=_settings())
        assert len(mock.calls) == 1
    assert isinstance(page, FetchedPage)
    assert page.status == 200


def test_503_retries_exactly_configured_times(entries: tuple[CorpusEntry, ...]) -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(entries[0].url).mock(return_value=httpx.Response(503))
        with pytest.raises(CorpusError, match="HTTP 503"):
            fetch(entries[0], settings=_settings(retries=2))
        assert len(mock.calls) == 3


def test_snapshot_writes_html_and_metadata(
    entries: tuple[CorpusEntry, ...], tmp_path: Path
) -> None:
    page = build_fetched_page(entries[0], _html(with_link=False), 200, entries[0].url)
    saved = snapshot(page, tmp_path)

    assert saved.html_path.exists()
    assert saved.meta_path.exists()
    assert saved.html_path.read_text(encoding="utf-8") == page.html
    meta = json.loads(saved.meta_path.read_text(encoding="utf-8"))
    assert set(meta) == {"url", "fetched_at", "status", "content_hash", "bytes"}
    assert meta["url"] == entries[0].url
    assert meta["status"] == 200
    assert meta["content_hash"].startswith("sha256:")
    # The saved bytes must hash to the recorded value, with no OS newline
    # translation in between; otherwise P3 fixtures would fail verification.
    file_hash = "sha256:" + hashlib.sha256(saved.html_path.read_bytes()).hexdigest()
    assert file_hash == meta["content_hash"]
    assert meta["bytes"] == len(saved.html_path.read_bytes())
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", meta["fetched_at"])


def test_five_offline_fixtures_are_saved() -> None:
    fixtures = sorted(Path("tests/fixtures/pages").glob("*.html"))
    assert len(fixtures) == 5
    for fixture in fixtures:
        assert len(fixture.read_text(encoding="utf-8")) >= MIN_HTML_CHARS


def test_cli_list_never_touches_network(entries: tuple[CorpusEntry, ...]) -> None:
    with respx.mock(assert_all_called=False) as mock:
        assert load_main(["--list"]) == 0
        assert len(mock.calls) == 0


def test_cli_all_writes_five_snapshots(tmp_path: Path) -> None:
    with respx.mock(assert_all_called=False) as mock:
        for entry in load_corpus():
            mock.get(entry.url).mock(
                return_value=httpx.Response(
                    200, text=_html(with_link=True), headers=CONTENT_TYPE
                )
            )
        assert load_main(["--all", "--out-dir", str(tmp_path)]) == 0
        assert len(mock.calls) == 5

    html_files = list(tmp_path.glob("*.html"))
    meta_files = list(tmp_path.glob("*.meta.json"))
    assert len(html_files) == 5
    assert len(meta_files) == 5
