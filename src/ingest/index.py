from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.errors import CorpusError
from src.ingest.embed import EmbedderProtocol
from src.rag.types import Chunk

DEFAULT_SMOKE_PATH = Path("eval/smoke_queries.json")
# P5 validates that the labeled chunk is retrievable in the candidate pool.
# Top-1 ranking is a P6 retrieval concern (synonyms + MMR).
SMOKE_TOP_K = 5
METADATA_FIELDS = (
    "scheme_id",
    "scheme_name",
    "page_type",
    "section",
    "source_url",
    "source_title",
    "fetched_at",
    "content_hash",
    "chunk_index",
    "token_count",
)


@dataclass(frozen=True)
class IndexStats:
    collection: str
    count: int
    fetched_at_min: str | None
    fetched_at_max: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SmokeResult:
    passed: int
    total: int
    failures: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.passed == self.total and self.total > 0


class Indexer:
    """Chroma PersistentClient wrapper with hash-based idempotent upserts."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
    ) -> None:
        self.settings = settings if settings is not None else get_settings()
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                import chromadb
                from chromadb.config import Settings as ChromaSettings

                self._client = chromadb.PersistentClient(
                    path=self.settings.chroma_dir,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            except Exception as exc:  # pragma: no cover - depends on installation
                raise CorpusError(f"Failed to open Chroma client: {exc}") from exc
        return self._client

    def collection(self, name: str | None = None) -> Any:
        collection_name = name if name is not None else self.settings.chroma_collection
        try:
            return self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:  # pragma: no cover - depends on Chroma runtime
            raise CorpusError(
                f"Failed to open collection {collection_name!r}: {exc}"
            ) from exc

    def existing_hashes(self, *, collection_name: str | None = None) -> dict[str, str]:
        records = self.collection(collection_name).get(include=["metadatas"])
        hashes: dict[str, str] = {}
        for chunk_id, metadata in zip(
            records["ids"], records["metadatas"], strict=True
        ):
            if metadata and metadata.get("content_hash"):
                hashes[str(chunk_id)] = str(metadata["content_hash"])
        return hashes

    def existing_ids(self, *, collection_name: str | None = None) -> set[str]:
        records = self.collection(collection_name).get(include=["metadatas"])
        return {str(chunk_id) for chunk_id in records["ids"]}

    def delete_missing(
        self, keep_ids: set[str], *, collection_name: str | None = None
    ) -> int:
        stale = self.existing_ids(collection_name=collection_name) - keep_ids
        if stale:
            self.collection(collection_name).delete(ids=sorted(stale))
        return len(stale)

    def upsert(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        *,
        collection_name: str | None = None,
    ) -> int:
        if len(chunks) != len(vectors):
            raise CorpusError("chunks and vectors must have the same length")
        if not chunks:
            return 0
        widths = {len(vector) for vector in vectors}
        if len(widths) != 1:
            raise CorpusError("embedding dimensions are inconsistent")
        collection = self.collection(collection_name)
        try:
            collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                embeddings=vectors,
                documents=[chunk.embed_text for chunk in chunks],
                metadatas=[
                    {field: getattr(chunk, field) for field in METADATA_FIELDS}
                    for chunk in chunks
                ],
            )
        except Exception as exc:  # pragma: no cover - depends on Chroma runtime
            raise CorpusError(f"Chroma upsert failed: {exc}") from exc
        return len(chunks)

    def stats(self, *, collection_name: str | None = None) -> IndexStats:
        collection = self.collection(collection_name)
        count = int(collection.count())
        records = collection.get(include=["metadatas"])
        dates = sorted(
            {
                str(metadata["fetched_at"])
                for metadata in records["metadatas"]
                if metadata and metadata.get("fetched_at")
            }
        )
        return IndexStats(
            collection=str(collection.name),
            count=count,
            fetched_at_min=dates[0] if dates else None,
            fetched_at_max=dates[-1] if dates else None,
        )

    def collection_names(self) -> list[str]:
        return [str(collection.name) for collection in self.client.list_collections()]

    def delete_collection(self, name: str) -> None:
        if name in self.collection_names():
            self.client.delete_collection(name)


def flip_collection(new_name: str, *, env_path: str | Path = Path(".env")) -> None:
    """Point CHROMA_COLLECTION at ``new_name`` in the env file, preserving others."""
    path = Path(env_path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    key = "CHROMA_COLLECTION"
    replaced = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith((f"{key}=", f"export {key}=")):
            lines[index] = f"{key}={new_name}"
            replaced = True
            break
    if not replaced:
        lines.append(f"{key}={new_name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    get_settings.cache_clear()


def promote_collection(
    new_name: str,
    *,
    indexer: Indexer,
    env_path: str | Path = Path(".env"),
    delete_old: bool = True,
    smoke: SmokeResult | None = None,
) -> tuple[str, str]:
    """Flip config to a verified collection, then delete the old one.

    The caller must run the smoke gate first; passing ``smoke`` is required so a
    promoted collection can never skip validation.
    """
    if smoke is None or not smoke.ok:
        raise CorpusError(
            "Refusing to promote a collection without a passing smoke gate"
        )
    old_name = indexer.settings.chroma_collection
    if new_name == old_name:
        return old_name, new_name
    stats = indexer.stats(collection_name=new_name)
    if not (40 <= stats.count <= 80):
        raise CorpusError(
            f"Refusing to promote {new_name!r} with {stats.count} chunks (expected 40-80)"
        )
    flip_collection(new_name, env_path=env_path)
    if delete_old:
        indexer.delete_collection(old_name)
    return old_name, new_name


def run_smoke(
    *,
    indexer: Indexer,
    embedder: EmbedderProtocol,
    queries_path: str | Path = DEFAULT_SMOKE_PATH,
    collection_name: str | None = None,
    top_k: int = SMOKE_TOP_K,
) -> SmokeResult:
    """Check that each labeled query finds its scheme/section in the top-k pool."""
    if top_k <= 0:
        raise CorpusError("Smoke top_k must be positive")
    payload = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    queries: list[dict[str, str]] = list(payload)
    failures: list[str] = []
    passed = 0
    for item in queries:
        query = str(item["query"])
        expected_scheme = str(item["expected_scheme_id"])
        expected_section = str(item["expected_section"])
        vector = embedder.embed_one(query)
        result = indexer.collection(collection_name).query(
            query_embeddings=[vector],
            n_results=top_k,
            where={"scheme_id": expected_scheme},
            include=["metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        found_rank = 0
        for rank, metadata in enumerate(metadatas, start=1):
            if (
                str(metadata.get("scheme_id", "")) == expected_scheme
                and str(metadata.get("section", "")) == expected_section
            ):
                found_rank = rank
                break
        if found_rank:
            passed += 1
            continue
        first = metadatas[0] if metadatas else {}
        observed = (
            f"{first.get('scheme_id', '')}/{first.get('section', '')}"
            if first
            else "no results"
        )
        failures.append(
            f"{query!r}: expected {expected_scheme}/{expected_section} in top "
            f"{top_k} (returned {len(ids)}), got {observed}"
        )
    return SmokeResult(passed=passed, total=len(queries), failures=tuple(failures))
