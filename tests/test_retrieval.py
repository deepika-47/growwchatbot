from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.cli.retrieve import main as retrieve_main
from src.config import Settings, get_retrieval_settings
from src.rag.resolve import SchemeIndex, load_scheme_index, resolve_scheme
from src.rag.retrieve import (
    ChromaRetriever,
    cosine_similarity,
    mmr,
    promote_fact_card,
)
from src.rag.synonyms import normalize_query
from src.rag.types import Chunk, ScoredChunk

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "chroma"
FIXTURE_COLLECTION = "hdfc_mf_faq_p6_fixture"
PROD_CHROMA = ROOT / "data" / "chroma"
PROD_COLLECTION = "hdfc_mf_faq_v1"
EVAL_PATH = ROOT / "eval" / "retrieval_queries.json"
SCHEME_IDS = (
    "hdfc-elss",
    "hdfc-flexi-cap",
    "hdfc-large-cap",
    "hdfc-mid-cap",
)


def _settings(chroma_dir: Path, collection: str) -> Settings:
    return get_retrieval_settings(None).model_copy(
        update={"chroma_dir": str(chroma_dir), "chroma_collection": collection}
    )


@pytest.fixture(scope="module")
def fixture_retriever() -> ChromaRetriever:
    return ChromaRetriever(_settings(FIXTURE_DIR, FIXTURE_COLLECTION))


@pytest.fixture(scope="module")
def prod_retriever() -> ChromaRetriever:
    return ChromaRetriever(_settings(PROD_CHROMA, PROD_COLLECTION))


@pytest.fixture(scope="module")
def scheme_index() -> SchemeIndex:
    return load_scheme_index()


def _scored(
    chunk_id: str, section: str, score: float, vector: tuple[float, ...]
) -> ScoredChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        scheme_id="hdfc-flexi-cap",
        scheme_name="HDFC Flexi Cap Fund - Direct Plan Growth",
        page_type="scheme",
        section=section,
        text="fixture",
        embed_text="fixture",
        source_url="https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
        source_title="HDFC Flexi Cap",
        fetched_at="2026-01-01",
        content_hash="fixture",
        chunk_index=0,
        token_count=1,
    )
    return ScoredChunk(chunk=chunk, score=score, vector=vector)


def test_fixture_has_twelve_chunks(fixture_retriever: ChromaRetriever) -> None:
    assert fixture_retriever.indexer.stats().count == 12


def test_synonyms_follow_architecture_map() -> None:
    assert normalize_query("TER of flexi cap") == (
        "expense ratio total expense ratio of flexi cap"
    )
    assert normalize_query("redemption charge for mid cap") == ("exit load for mid cap")
    assert normalize_query("min SIP") == "minimum sip"
    assert normalize_query("lockin") == "lock-in period"
    assert normalize_query("risk level") == "riskometer risk level level"
    # Already-expanded terms must not be expanded twice.
    assert normalize_query("exit load of flexi cap") == "exit load of flexi cap"


def test_term_ter_retrieves_the_fact_card(
    fixture_retriever: ChromaRetriever,
) -> None:
    results = fixture_retriever.retrieve("TER of flexi cap", scheme_id="hdfc-flexi-cap")
    assert results
    assert results[0].chunk.section == "Fact Card"
    assert "TER" in results[0].chunk.text


def test_scheme_filter_isolates_all_four_schemes(
    fixture_retriever: ChromaRetriever,
) -> None:
    for scheme_id in SCHEME_IDS:
        results = fixture_retriever.retrieve("exit load", scheme_id=scheme_id)
        assert results, scheme_id
        assert all(item.chunk.scheme_id == scheme_id for item in results)


def test_nonsense_query_returns_empty(fixture_retriever: ChromaRetriever) -> None:
    assert fixture_retriever.retrieve("what is the weather in Tokyo") == []


def test_mmr_reduces_near_duplicate_pairs() -> None:
    candidates = [
        _scored("leading", "Exit Load", 0.90, (1.0, 0.0, 0.0)),
        _scored("duplicate", "Exit Load Details", 0.88, (0.99, 0.14, 0.0)),
        _scored("diverse", "Fact Card", 0.70, (0.0, 1.0, 0.0)),
    ]
    plain = sorted(candidates, key=lambda item: item.score, reverse=True)[:2]
    plain_similarity = cosine_similarity(plain[0].vector, plain[1].vector)
    selected = mmr(candidates, k=2, lam=0.7)
    mmr_similarity = cosine_similarity(selected[0].vector, selected[1].vector)
    assert [item.chunk.chunk_id for item in selected] == ["leading", "diverse"]
    assert mmr_similarity < plain_similarity


def test_fact_card_promotion_respects_the_floor() -> None:
    candidates = [
        _scored("exit", "Exit Load", 0.90, (1.0, 0.0)),
        _scored("card", "Fact Card", 0.36, (0.8, 0.2)),
    ]
    promoted = promote_fact_card(candidates, min_score=0.35)
    assert promoted[0].chunk.chunk_id == "card"
    assert [item.chunk.chunk_id for item in promote_fact_card(candidates, 0.40)] == [
        "exit",
        "card",
    ]


def test_resolver_uses_alias_fuzzy_ambiguity_and_session(
    scheme_index: SchemeIndex,
) -> None:
    alias = resolve_scheme("exit load of flexi cap", index=scheme_index)
    assert (alias.scheme_id, alias.source, alias.confidence) == (
        "hdfc-flexi-cap",
        "alias",
        1.0,
    )
    ambiguous = resolve_scheme("cap fund", index=scheme_index)
    assert ambiguous.scheme_id is None
    assert ambiguous.source == "fuzzy"
    assert len(ambiguous.candidates) >= 3
    session = resolve_scheme(
        "exit load", last_scheme_id="hdfc-elss", index=scheme_index
    )
    assert (session.scheme_id, session.source) == ("hdfc-elss", "session")


@pytest.mark.skipif(
    not (PROD_CHROMA / "chroma.sqlite3").exists(), reason="P5 index not built"
)
def test_twenty_query_top1_hit_rate_is_at_least_ninety_percent(
    prod_retriever: ChromaRetriever, scheme_index: SchemeIndex
) -> None:
    items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    assert len(items) == 20
    hits = 0
    for item in items:
        resolution = resolve_scheme(item["query"], index=scheme_index)
        results = prod_retriever.retrieve(item["query"], scheme_id=resolution.scheme_id)
        if results and results[0].chunk.scheme_id == item["expected_scheme_id"]:
            hits += 1
    assert hits / len(items) >= 0.90


@pytest.mark.skipif(
    not (PROD_CHROMA / "chroma.sqlite3").exists(), reason="P5 index not built"
)
def test_demo_query_leads_with_the_fact_card(
    prod_retriever: ChromaRetriever, scheme_index: SchemeIndex
) -> None:
    resolution = resolve_scheme("exit load of flexi cap", index=scheme_index)
    results = prod_retriever.retrieve(
        "exit load of flexi cap", scheme_id=resolution.scheme_id
    )
    assert results
    assert results[0].chunk.chunk_id == "hdfc-flexi-cap__fact-card__000"


def test_cli_runs_without_a_groq_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    code = retrieve_main(
        [
            "what is the weather in Tokyo",
            "--chroma-dir",
            str(FIXTURE_DIR),
            "--collection",
            FIXTURE_COLLECTION,
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["results"] == []
