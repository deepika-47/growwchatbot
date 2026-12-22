from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from math import sqrt
from typing import Any, Literal, cast

from src.config import Settings, get_retrieval_settings
from src.ingest.embed import embed_one
from src.ingest.index import Indexer
from src.rag.synonyms import normalize_query
from src.rag.types import Chunk, ScoredChunk

EmbedFn = Callable[[str], list[float]]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity for already-normalized or raw vectors."""
    if not left or not right:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


FACT_CARD_SECTION = "Fact Card"


def promote_fact_card(
    candidates: Sequence[ScoredChunk], min_score: float
) -> list[ScoredChunk]:
    """Lead with the P4 fact card when it clears the floor.

    The fact card is the canonical scheme summary. Promoting it only after the
    similarity gate keeps weak cards from displacing genuinely relevant text.
    """
    eligible = [
        candidate
        for candidate in candidates
        if candidate.chunk.section == FACT_CARD_SECTION and candidate.score >= min_score
    ]
    if not eligible:
        return list(candidates)
    lead = max(eligible, key=lambda candidate: candidate.score)
    return [lead] + [
        candidate
        for candidate in candidates
        if candidate.chunk.chunk_id != lead.chunk.chunk_id
    ]


def mmr(
    candidates: Sequence[ScoredChunk],
    k: int,
    lam: float,
    *,
    lead: ScoredChunk | None = None,
) -> list[ScoredChunk]:
    """Select k chunks balancing relevance and redundancy.

    ``lead`` seeds the picked set so a canonical fact card can be retained
    without losing its redundancy effect on later selections.
    """
    if k <= 0:
        return []
    picked: list[ScoredChunk] = [lead] if lead is not None else []
    pool = [
        candidate
        for candidate in candidates
        if lead is None or candidate.chunk.chunk_id != lead.chunk.chunk_id
    ]
    while pool and len(picked) < k:

        def value(candidate: ScoredChunk) -> float:
            relevance = lam * candidate.score
            redundancy = (
                (1 - lam)
                * max(
                    cosine_similarity(candidate.vector, selected.vector)
                    for selected in picked
                )
                if picked
                else 0.0
            )
            return relevance - redundancy

        best = max(pool, key=value)
        picked.append(best)
        pool.remove(best)
    return picked


def _metadata_str(metadata: dict[str, Any], key: str) -> str:
    value = metadata.get(key)
    return "" if value is None else str(value)


def _metadata_int(metadata: dict[str, Any], key: str) -> int:
    value = metadata.get(key, 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _scored_chunk(
    chunk_id: str,
    document: str,
    metadata: dict[str, Any],
    distance: float,
    vector: Sequence[float],
) -> ScoredChunk:
    page_type = _metadata_str(metadata, "page_type")
    if page_type not in {"amc", "scheme"}:
        page_type = "scheme"
    chunk = Chunk(
        chunk_id=chunk_id,
        scheme_id=_metadata_str(metadata, "scheme_id"),
        scheme_name=_metadata_str(metadata, "scheme_name"),
        page_type=cast(Literal["amc", "scheme"], page_type),
        section=_metadata_str(metadata, "section"),
        text=document,
        embed_text=document,
        source_url=_metadata_str(metadata, "source_url"),
        source_title=_metadata_str(metadata, "source_title"),
        fetched_at=_metadata_str(metadata, "fetched_at"),
        content_hash=_metadata_str(metadata, "content_hash"),
        chunk_index=_metadata_int(metadata, "chunk_index"),
        token_count=_metadata_int(metadata, "token_count"),
    )
    return ScoredChunk(
        chunk=chunk,
        score=1.0 - float(distance),
        vector=tuple(float(value) for value in vector),
    )


class ChromaRetriever:
    """Query the P5 index with scheme filtering, MMR and a similarity floor."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        indexer: Indexer | None = None,
        embed: EmbedFn | None = None,
    ) -> None:
        self.settings = settings if settings is not None else get_retrieval_settings()
        self.indexer = indexer if indexer is not None else Indexer(self.settings)
        self.embed: EmbedFn = (
            embed
            if embed is not None
            else lambda text: embed_one(text, settings=self.settings)
        )

    def retrieve(
        self, query: str, scheme_id: str | None = None, k: int | None = None
    ) -> list[ScoredChunk]:
        if k is None:
            k = self.settings.top_k
        normalized = normalize_query(query)
        vector = self.embed(normalized)
        where = {"scheme_id": scheme_id} if scheme_id else None
        result: dict[str, Any] = self.indexer.collection().query(
            query_embeddings=[vector],
            n_results=self.settings.candidate_pool,
            where=where,
            include=["documents", "metadatas", "distances", "embeddings"],
        )
        ids = (result.get("ids") or [[]])[0]
        if not ids:
            return []
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        embeddings = (result.get("embeddings") or [[]])[0]

        scored: list[ScoredChunk] = []
        for chunk_id, document, metadata, distance, embedding in zip(
            ids, documents, metadatas, distances, embeddings, strict=True
        ):
            if document is None or metadata is None:
                continue
            scored.append(
                _scored_chunk(
                    str(chunk_id),
                    str(document),
                    cast(dict[str, Any], metadata),
                    float(distance),
                    embedding,
                )
            )
        if not scored:
            return []
        scored.sort(key=lambda item: item.score, reverse=True)
        ranked = (
            promote_fact_card(scored, self.settings.min_score)
            if scheme_id is not None
            else scored
        )
        lead = (
            ranked[0]
            if scheme_id is not None and ranked[0].chunk.section == FACT_CARD_SECTION
            else None
        )
        selected = mmr(ranked, k, self.settings.mmr_lambda, lead=lead)
        if selected and selected[0].score < self.settings.min_score:
            return []
        return selected

    async def aretrieve(
        self, query: str, scheme_id: str | None = None, k: int = 4
    ) -> list[ScoredChunk]:
        """Async path for P7; model inference never blocks the event loop."""
        return await asyncio.to_thread(self.retrieve, query, scheme_id, k)
