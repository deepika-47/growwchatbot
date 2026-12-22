from __future__ import annotations

import asyncio
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from math import sqrt
from pathlib import Path
from typing import Any, Literal, cast

from src.config import Settings, get_retrieval_settings
from src.errors import CorpusError
from src.rag.synonyms import normalize_query
from src.rag.types import Chunk, ScoredChunk

EmbedFn = Callable[[str], list[float]]


def _load_embed_one() -> Any:
    from src.ingest.embed import embed_one

    return embed_one


def _load_indexer_cls() -> Any:
    from src.ingest.index import Indexer

    return Indexer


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
        indexer: Any | None = None,
        embed: EmbedFn | None = None,
    ) -> None:
        self.settings = settings if settings is not None else get_retrieval_settings()
        Indexer = _load_indexer_cls()
        embed_one = _load_embed_one()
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


def _chunk_from_record(
    record: dict[str, Any], score: float, vector: Sequence[float] | None = None
) -> ScoredChunk:
    chunk = Chunk(
        chunk_id=str(record.get("chunk_id") or ""),
        scheme_id=str(record.get("scheme_id") or ""),
        scheme_name=str(record.get("scheme_name") or ""),
        page_type=cast(Any, record.get("page_type") or "scheme"),
        section=str(record.get("section") or ""),
        text=str(record.get("text") or ""),
        embed_text=str(record.get("embed_text") or record.get("text") or ""),
        source_url=str(record.get("source_url") or ""),
        source_title=str(record.get("source_title") or ""),
        fetched_at=str(record.get("fetched_at") or ""),
        content_hash=str(record.get("content_hash") or ""),
        chunk_index=int(record.get("chunk_index") or 0),
        token_count=int(record.get("token_count") or 0),
    )
    return ScoredChunk(chunk=chunk, score=score, vector=tuple(vector or ()))


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "about",
        "and",
        "any",
        "are",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "was",
        "when",
        "what",
        "with",
        "you",
    }
)


def _stem(token: str) -> str:
    for suffix in ("ions", "ion", "ed", "ing", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def _tokens(text: str) -> list[str]:
    return [
        _stem(tok)
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 2 and tok not in _STOPWORDS
    ]


class _BM25Index:
    """Pure-Python BM25 fallback when sentence-transformers is unavailable."""

    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self.docs: list[list[str]] = [
            _tokens(
                f"{record.get('section') or ''} "
                f"{record.get('scheme_name') or ''} "
                f"{record.get('embed_text') or record.get('text') or ''}"
            )
            for record in records
        ]
        self.lengths = [len(doc) for doc in self.docs]
        self.avgdl = (
            sum(self.lengths) / len(self.lengths) if self.lengths else 1.0
        ) or 1.0
        self.df = Counter(tok for doc in self.docs for tok in set(doc))
        self.n = len(records)

    def scores(self, query: str) -> list[float]:
        terms = set(_tokens(query))
        if not terms or not self.n:
            return [0.0] * self.n
        k1, b = 1.5, 0.75
        idfs = {
            term: math.log(
                1.0
                + (self.n - self.df.get(term, 0) + 0.5) / (self.df.get(term, 0) + 0.5)
            )
            for term in terms
        }
        total_idf = sum(idfs.values()) or 1.0
        raw: list[float] = []
        for doc, dl in zip(self.docs, self.lengths, strict=True):
            tf = Counter(doc)
            score = 0.0
            coverage = 0.0
            for term, idf in idfs.items():
                freq = tf.get(term, 0)
                if not freq:
                    continue
                coverage += idf
                score += (
                    idf
                    * (freq * (k1 + 1))
                    / (freq + k1 * (1 - b + b * dl / self.avgdl))
                )
            raw.append(0.6 * score + 0.4 * (coverage / total_idf))
        peak = max(raw, default=0.0)
        return [value / peak for value in raw] if peak > 0 else raw


class PrecomputedRetriever:
    """Retriever over precomputed chunk vectors (serverless-friendly)."""

    def __init__(
        self, settings: Settings | None = None, *, embed: EmbedFn | None = None
    ) -> None:
        self.settings = settings if settings is not None else get_retrieval_settings()
        self.embed = embed
        self._embed_unavailable = False
        self._records: list[dict[str, Any]] | None = None
        self._bm25: _BM25Index | None = None

    def _load(self) -> list[dict[str, Any]]:
        if self._records is not None:
            return self._records
        path = Path(self.settings.precomputed_chunks_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload.get("chunks", []) if isinstance(payload, dict) else []
        self._records = [r for r in records if isinstance(r, dict)]
        self._bm25 = _BM25Index(self._records)
        return self._records

    def _embed_query(self, query: str) -> list[float] | None:
        if self._embed_unavailable:
            return None
        fn = self.embed
        if fn is None:
            try:
                loaded = _load_embed_one()
            except (ImportError, OSError):
                self._embed_unavailable = True
                return None
            fn = lambda text: loaded(text, settings=self.settings)
            self.embed = fn
        assert fn is not None
        try:
            return list(fn(query))
        except (CorpusError, ImportError, OSError, ValueError):
            self._embed_unavailable = True
            return None

    def retrieve(
        self, query: str, scheme_id: str | None = None, k: int | None = None
    ) -> list[ScoredChunk]:
        if k is None:
            k = self.settings.top_k
        normalized = normalize_query(query)
        qvec = self._embed_query(normalized)
        records = self._load()
        assert self._bm25 is not None
        lexical = self._bm25.scores(normalized) if qvec is None else None
        scored: list[ScoredChunk] = []
        for index, record in enumerate(records):
            if scheme_id and str(record.get("scheme_id")) != scheme_id:
                continue
            vec = record.get("embedding")
            if qvec is not None and isinstance(vec, list):
                score = cosine_similarity(qvec, [float(x) for x in vec])
            else:
                score = lexical[index] if lexical is not None else 0.0
            scored.append(
                _chunk_from_record(
                    record, score, vec if isinstance(vec, list) else None
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        candidates = [
            item
            for item in scored[: self.settings.candidate_pool]
            if item.score >= self.settings.min_score
        ]
        if not candidates and scored:
            candidates = scored[: self.settings.candidate_pool]
        promoted = promote_fact_card(candidates, self.settings.min_score)
        lead = (
            promoted[0]
            if promoted
            and promoted[0].chunk.section == FACT_CARD_SECTION
            and promoted[0].score >= self.settings.min_score
            else None
        )
        return mmr(promoted, k, self.settings.mmr_lambda, lead=lead)

    async def aretrieve(
        self, query: str, scheme_id: str | None = None, k: int | None = None
    ) -> list[ScoredChunk]:
        return await asyncio.to_thread(self.retrieve, query, scheme_id, k)


def get_retriever(settings: Settings | None = None) -> Any:
    cfg = settings if settings is not None else get_retrieval_settings()
    precomputed = Path(cfg.precomputed_chunks_path)
    chroma = Path(cfg.chroma_dir)
    # Default to precomputed vectors (no Chroma/torch needed). Set
    # USE_CHROMA=1 in .env for local/dev parity with the Chroma index.
    if cfg.use_chroma and chroma.exists():
        return ChromaRetriever(cfg)
    if precomputed.is_file():
        return PrecomputedRetriever(cfg)
    if chroma.exists():
        return ChromaRetriever(cfg)
    return PrecomputedRetriever(cfg)
