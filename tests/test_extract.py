from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.cli.extract import main as extract_main
from src.errors import CorpusError
from src.ingest.corpus import load_corpus
from src.ingest.extract import (
    DEFAULT_SELECTORS,
    SelectorConfig,
    load_selectors,
    parse_page,
    read_raw_page,
    validate,
    write_processed,
)
from src.rag.types import ParsedPage

FIXTURES = Path("tests/fixtures/pages")
REQUIRED_KEYS = {
    "slug",
    "scheme_id",
    "page_type",
    "source_url",
    "source_title",
    "fetched_at",
    "content_hash",
    "sections",
    "facts",
}


@pytest.fixture(scope="module")
def config() -> SelectorConfig:
    return load_selectors()


@pytest.fixture(scope="module")
def pages(config: SelectorConfig) -> tuple[ParsedPage, ...]:
    return tuple(
        parse_page(entry, read_raw_page(entry, FIXTURES), config)
        for entry in load_corpus()
    )


def test_all_five_offline_pages_parse(pages: tuple[ParsedPage, ...]) -> None:
    assert len(pages) == 5
    assert all(isinstance(page, ParsedPage) for page in pages)
    assert all(page.sections for page in pages)


def test_lock_in_is_populated_only_for_elss(pages: tuple[ParsedPage, ...]) -> None:
    by_slug = {page.entry.slug: page for page in pages}
    assert by_slug["hdfc-elss"].facts["lock_in"] == "3Y Lock-in"
    for slug, page in by_slug.items():
        if slug != "hdfc-elss":
            assert page.facts.get("lock_in") is None


def test_every_non_null_fact_is_verbatim_in_raw_html(
    pages: tuple[ParsedPage, ...],
) -> None:
    for page in pages:
        if page.entry.page_type == "amc":
            continue
        raw = (FIXTURES / f"{page.entry.slug}.html").read_text(encoding="utf-8")
        values = [value for value in page.facts.values() if value is not None]
        assert values
        for value in values:
            assert value in raw, f"{page.entry.slug}: {value!r} not in raw HTML"


def test_noise_does_not_appear_in_sections(pages: tuple[ParsedPage, ...]) -> None:
    for page in pages:
        text = " ".join(section.text for section in page.sections).lower()
        for phrase in (
            "swp calculator",
            "also manages these schemes",
            "view mutual funds from other amcs",
            "returns calculator",
        ):
            assert phrase not in text, f"{page.entry.slug}: {phrase!r} survived"


def test_scheme_pages_have_six_or_more_facts_and_amc_has_none(
    pages: tuple[ParsedPage, ...],
) -> None:
    for page in pages:
        filled = sum(value is not None for value in page.facts.values())
        if page.entry.page_type == "amc":
            assert filled == 0
        else:
            assert filled >= 6


def test_provenance_comes_from_title_and_p2_metadata(
    pages: tuple[ParsedPage, ...],
) -> None:
    for page in pages:
        meta = json.loads(
            (FIXTURES / f"{page.entry.slug}.meta.json").read_text(encoding="utf-8")
        )
        assert page.source_title.startswith("HDFC ")
        assert page.source_title == page.source_title.strip()
        assert page.fetched_at == meta["fetched_at"]
        assert page.content_hash == meta["content_hash"]
        assert page.content_hash.startswith("sha256:")


def test_selector_change_requires_no_python_edit(
    tmp_path: Path, config: SelectorConfig
) -> None:
    payload = json.loads(Path(DEFAULT_SELECTORS).read_text(encoding="utf-8"))
    payload["fact_patterns"]["benchmark"] = r"(NIFTY)"
    custom = tmp_path / "selectors.json"
    custom.write_text(json.dumps(payload), encoding="utf-8")

    entry = next(e for e in load_corpus() if e.slug == "hdfc-elss")
    changed = parse_page(entry, read_raw_page(entry, FIXTURES), load_selectors(custom))
    assert changed.facts["benchmark"] == "NIFTY"


def test_write_processed_produces_full_schema(
    pages: tuple[ParsedPage, ...], tmp_path: Path
) -> None:
    path = write_processed(pages[0], tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert REQUIRED_KEYS <= set(payload)
    assert isinstance(payload["sections"], list) and payload["sections"]
    assert set(payload["sections"][0]) == {"heading", "level", "text"}
    assert set(payload["facts"]) == set(
        next(e for e in load_corpus() if e.slug == pages[0].entry.slug).expected_facts
    )


def test_output_is_deterministic(pages: tuple[ParsedPage, ...], tmp_path: Path) -> None:
    first = write_processed(pages[0], tmp_path / "one")
    second = write_processed(pages[0], tmp_path / "two")
    assert first.read_bytes() == second.read_bytes()


def test_cli_extracts_all_five_from_fixtures(tmp_path: Path) -> None:
    assert extract_main(["--raw-dir", str(FIXTURES), "--out-dir", str(tmp_path)]) == 0
    assert len(list(tmp_path.glob("*.json"))) == 5
    assert (
        json.loads((tmp_path / "hdfc-elss.json").read_text(encoding="utf-8"))["facts"][
            "lock_in"
        ]
        == "3Y Lock-in"
    )


def test_validate_rejects_missing_elss_lock_in(
    pages: tuple[ParsedPage, ...],
) -> None:
    elss = next(page for page in pages if page.entry.slug == "hdfc-elss")
    broken = ParsedPage(
        entry=elss.entry,
        source_title=elss.source_title,
        fetched_at=elss.fetched_at,
        content_hash=elss.content_hash,
        sections=elss.sections,
        facts={**elss.facts, "lock_in": None},
    )
    with pytest.raises(CorpusError, match="lock_in is required"):
        validate(broken)
