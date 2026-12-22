from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import Settings, get_settings
from src.ingest.build import BuildReport, run_build
from src.ingest.chunk import load_chunks_jsonl
from src.ingest.embed import embed_one
from src.ingest.index import (
    DEFAULT_SMOKE_PATH,
    Indexer,
    IndexStats,
    SmokeResult,
    promote_collection,
    run_smoke,
)
from src.rag.types import Chunk

RAW_DIR = Path("data/raw")


@dataclass(frozen=True)
class BuiltIndex:
    first: BuildReport
    second: BuildReport
    first_ids: set[str]
    second_ids: set[str]
    indexer: Indexer
    chroma_dir: Path
    chunks_path: Path
    collection: str


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(
        groq_api_key="test-key-for-p5",
        _env_file=None,
        embed_batch_size=32,
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory, settings: Settings) -> BuiltIndex:
    root = tmp_path_factory.mktemp("build")
    chroma_dir = root / "chroma"
    collection = "test_faq_v1"
    common = {
        "settings": settings,
        "raw_dir": RAW_DIR,
        "processed_dir": root / "processed",
        "chunks_path": root / "chunks.jsonl",
        "chroma_dir": chroma_dir,
        "collection": collection,
    }
    first = run_build(**common)
    indexer = Indexer(
        settings.model_copy(
            update={
                "chroma_dir": str(chroma_dir),
                "chroma_collection": collection,
            }
        )
    )
    first_ids = indexer.existing_ids()
    second = run_build(**common)
    second_ids = indexer.existing_ids()
    return BuiltIndex(
        first=first,
        second=second,
        first_ids=first_ids,
        second_ids=second_ids,
        indexer=indexer,
        chroma_dir=chroma_dir,
        chunks_path=root / "chunks.jsonl",
        collection=collection,
    )


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def test_build_report_has_five_green_stages(built: BuiltIndex) -> None:
    report = built.first
    assert report.load_pages == 5
    assert report.extract_pages == 5
    assert report.facts == 33
    assert 40 <= report.chunks <= 80
    assert report.fact_cards == 5
    assert report.dimension == 384
    assert report.collection == built.collection
    assert report.index_count == report.chunks
    rendered = report.render()
    for stage in ("LOAD", "EXTRACT", "CHUNK", "EMBED", "INDEX"):
        assert stage in rendered


def test_rebuild_is_idempotent(built: BuiltIndex) -> None:
    assert built.first.chunks == built.second.chunks
    assert built.first_ids == built.second_ids
    assert built.second.new_vectors == 0
    assert built.second.index_count == built.first.index_count


def test_collection_count_matches_chunk_file(built: BuiltIndex) -> None:
    stats = built.indexer.stats()
    assert stats.count == len(load_chunks_jsonl(built.chunks_path))
    assert stats.fetched_at_min is not None
    assert stats.fetched_at_max is not None
    assert stats.fetched_at_min <= stats.fetched_at_max


def test_scheme_filter_returns_only_that_scheme(built: BuiltIndex) -> None:
    records = built.indexer.collection().get(
        where={"scheme_id": "hdfc-elss"}, include=["metadatas"]
    )
    assert records["ids"]
    assert all(str(chunk_id).startswith("hdfc-elss__") for chunk_id in records["ids"])
    assert all(
        metadata["scheme_id"] == "hdfc-elss" for metadata in records["metadatas"]
    )


def test_vectors_are_384_dim_and_l2_normalized(settings: Settings) -> None:
    vector = embed_one("elss lock in", settings=settings)
    assert len(vector) == 384
    assert math.sqrt(sum(value * value for value in vector)) == pytest.approx(
        1.0, abs=1e-3
    )


def test_self_similarity_is_one_and_other_scheme_is_lower(settings: Settings) -> None:
    chunks: list[Chunk] = load_chunks_jsonl()
    cards = {chunk.scheme_id: chunk for chunk in chunks if chunk.section == "Fact Card"}
    elss = cards["hdfc-elss"].embed_text
    flexi = cards["hdfc-flexi-cap"].embed_text
    self_vector = embed_one(elss, settings=settings)
    other_vector = embed_one(flexi, settings=settings)
    assert _dot(self_vector, self_vector) == pytest.approx(1.0, abs=1e-3)
    assert _dot(self_vector, other_vector) < 1.0


def test_smoke_gate_passes(built: BuiltIndex, settings: Settings) -> None:
    class SmokeEmbedder:
        def embed_one(self, query: str) -> list[float]:
            return embed_one(query, settings=settings)

    result = run_smoke(
        indexer=built.indexer,
        embedder=SmokeEmbedder(),
        collection_name=built.collection,
    )
    assert result.ok, result.failures
    assert result.total == 10


def test_smoke_gate_detects_a_missed_candidate(
    built: BuiltIndex, settings: Settings
) -> None:
    class SmokeEmbedder:
        def embed_one(self, query: str) -> list[float]:
            return embed_one(query, settings=settings)

    result = run_smoke(
        indexer=built.indexer,
        embedder=SmokeEmbedder(),
        collection_name=built.collection,
        top_k=1,
    )
    assert not result.ok
    assert any("in top 1" in failure for failure in result.failures)


def test_smoke_queries_are_ten_labeled_entries() -> None:
    payload = json.loads(DEFAULT_SMOKE_PATH.read_text(encoding="utf-8"))
    assert len(payload) == 10
    assert all(
        {"query", "expected_scheme_id", "expected_section"} <= set(item)
        for item in payload
    )


def test_health_reports_ready_after_build(
    built: BuiltIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHROMA_DIR", str(built.chroma_dir))
    monkeypatch.setenv("CHROMA_COLLECTION", built.collection)
    monkeypatch.setenv("USE_CHROMA", "true")
    get_settings.cache_clear()
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["index_loaded"] is True
    assert body["chunks"] == built.first.chunks


def test_promote_flips_env_then_deletes_old_collection(
    settings: Settings, tmp_path: Path
) -> None:
    chroma_dir = tmp_path / "promote-chroma"
    indexer = Indexer(
        settings.model_copy(
            update={
                "chroma_dir": str(chroma_dir),
                "chroma_collection": "old_collection",
            }
        )
    )
    new = indexer.collection("new_collection")
    old = indexer.collection("old_collection")
    old.upsert(
        ids=["old__000"],
        embeddings=[[0.0] * 384],
        documents=["old"],
        metadatas=[{"fetched_at": "2026-01-01"}],
    )
    new.upsert(
        ids=[f"new__{index:03d}" for index in range(45)],
        embeddings=[[0.0] * 384 for _ in range(45)],
        documents=["new"] * 45,
        metadatas=[{"fetched_at": "2026-01-02"}] * 45,
    )
    env_path = tmp_path / ".env"
    env_path.write_text("GROQ_API_KEY=test-key\nCHROMA_COLLECTION=old_collection\n")
    old_name, new_name = promote_collection(
        "new_collection",
        indexer=indexer,
        env_path=env_path,
        smoke=SmokeResult(passed=10, total=10, failures=()),
    )
    assert (old_name, new_name) == ("old_collection", "new_collection")
    assert "CHROMA_COLLECTION=new_collection" in env_path.read_text()
    assert "GROQ_API_KEY=test-key" in env_path.read_text()
    assert "old_collection" not in indexer.collection_names()
    assert "new_collection" in indexer.collection_names()


def test_promote_requires_passing_smoke(settings: Settings, tmp_path: Path) -> None:
    indexer = Indexer(
        settings.model_copy(update={"chroma_dir": str(tmp_path / "no-promote")})
    )
    with pytest.raises(Exception, match="smoke gate"):
        promote_collection(
            "anything",
            indexer=indexer,
            env_path=tmp_path / ".env",
            smoke=SmokeResult(passed=9, total=10, failures=("one query",)),
        )
    assert not (tmp_path / ".env").exists()


def test_stats_dataclass_shape() -> None:
    stats = IndexStats("c", 2, "2026-01-01", "2026-01-02")
    assert stats.to_dict() == {
        "collection": "c",
        "count": 2,
        "fetched_at_min": "2026-01-01",
        "fetched_at_max": "2026-01-02",
    }
