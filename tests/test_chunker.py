from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest

from src.cli.chunks import main as chunks_main
from src.ingest.chunk import (
    FACT_LABELS,
    _repair_label_value_splits,
    build_chunks,
    build_fact_card,
    count_tokens,
    load_chunks_jsonl,
    write_chunks_jsonl,
)
from src.ingest.corpus import SOURCE_URLS, load_corpus
from src.ingest.extract import (
    load_selectors,
    parse_page,
    read_raw_page,
    write_processed,
)
from src.rag.types import Chunk, ParsedPage
from src.registry import load_registry

FIXTURES = Path("tests/fixtures/pages")
REQUIRED_FIELDS = (
    "chunk_id",
    "scheme_id",
    "scheme_name",
    "page_type",
    "section",
    "text",
    "embed_text",
    "source_url",
    "source_title",
    "fetched_at",
    "content_hash",
    "chunk_index",
    "token_count",
)


@pytest.fixture(scope="module")
def processed_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("processed")
    config = load_selectors()
    for entry in load_corpus():
        page = parse_page(entry, read_raw_page(entry, FIXTURES), config)
        write_processed(page, directory)
    return directory


@pytest.fixture(scope="module")
def chunks(processed_dir: Path) -> list[Chunk]:
    return build_chunks(processed_dir=processed_dir, raw_dir=FIXTURES)


def _raw_for(scheme_id: str) -> str:
    entry = next(e for e in load_corpus() if e.scheme_id == scheme_id)
    return (FIXTURES / f"{entry.slug}.html").read_text(encoding="utf-8")


# --- Six build-time invariants -------------------------------------------------


def test_no_cross_scheme_chunks(chunks: list[Chunk]) -> None:
    corpus_ids = {entry.scheme_id for entry in load_corpus()}
    for chunk in chunks:
        assert chunk.scheme_id in corpus_ids
        assert chunk.chunk_id.startswith(f"{chunk.scheme_id}__")


def test_token_counts_within_bounds(chunks: list[Chunk]) -> None:
    for chunk in chunks:
        assert 80 <= chunk.token_count <= 600
        assert count_tokens(chunk.text) == chunk.token_count


def test_all_metadata_fields_present(chunks: list[Chunk]) -> None:
    for chunk in chunks:
        record = asdict(chunk)
        for field in REQUIRED_FIELDS:
            assert field in record
            assert record[field] not in (None, "")
        assert chunk.embed_text == (
            f"Scheme: {chunk.scheme_name} | Section: {chunk.section}\n{chunk.text}"
        )


def test_source_urls_are_allowlisted(chunks: list[Chunk]) -> None:
    assert chunks
    assert all(chunk.source_url in SOURCE_URLS for chunk in chunks)


def test_fact_card_values_are_verbatim_in_raw(chunks: list[Chunk]) -> None:
    cards = [chunk for chunk in chunks if chunk.section == "Fact Card"]
    assert len(cards) == 5
    assert {card.scheme_id for card in cards} == {
        entry.scheme_id for entry in load_corpus()
    }
    for card in cards:
        assert card.chunk_index == 0
        assert card.chunk_id == f"{card.scheme_id}__fact-card__000"
        raw = _raw_for(card.scheme_id)
        for line in card.text.splitlines():
            value = line.split(":", 1)[1].strip()
            assert value
            assert value in raw, f"{card.chunk_id}: {value!r}"


def test_chunk_count_in_expected_range(chunks: list[Chunk]) -> None:
    assert 40 <= len(chunks) <= 80


# --- Additional P4 guarantees --------------------------------------------------


def test_label_value_repair_merges_orphan_label_backward() -> None:
    repaired = _repair_label_value_splits(
        [
            "Some preceding sentence about expense ratio.",
            "Exit Load:",
        ]
    )
    assert len(repaired) == 1
    assert "Exit Load:" in repaired[0]


def test_fact_card_is_reproducible(chunks: list[Chunk], processed_dir: Path) -> None:
    card = next(chunk for chunk in chunks if chunk.scheme_id == "hdfc-elss")
    pages: dict[str, ParsedPage] = {}
    config = load_selectors()
    for entry in load_corpus():
        page = parse_page(entry, read_raw_page(entry, FIXTURES), config)
        pages[entry.scheme_id] = page
    page = pages["hdfc-elss"]
    name = load_registry().by_id["hdfc-elss"].display_name
    rebuilt = build_fact_card(page, scheme_name=name, raw_html=_raw_for("hdfc-elss"))
    assert rebuilt is not None
    assert rebuilt == card
    for field, label in FACT_LABELS.items():
        value = page.facts.get(field)
        if value is None:
            continue
        assert f"{label}: {value}" in card.text


def test_deterministic_jsonl_across_two_runs(
    chunks: list[Chunk], processed_dir: Path, tmp_path: Path
) -> None:
    first = write_chunks_jsonl(chunks, tmp_path / "first.jsonl")
    second_chunks = build_chunks(processed_dir=processed_dir, raw_dir=FIXTURES)
    second = write_chunks_jsonl(second_chunks, tmp_path / "second.jsonl")
    assert first.read_bytes() == second.read_bytes()
    assert load_chunks_jsonl(first) == load_chunks_jsonl(second)


def test_cli_prints_fact_card_and_chunk_ids(
    chunks: list[Chunk], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_chunks_jsonl(chunks, tmp_path / "chunks.jsonl")
    assert chunks_main(["--scheme", "hdfc-elss", "--chunks", str(path)]) == 0
    out = capsys.readouterr().out
    assert "hdfc-elss__fact-card__000" in out
    assert "Exit Load: Nil" in out
    assert "CHUNK ID" in out
