from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from src.config import Settings, get_settings
from src.errors import CorpusError
from src.rag.types import Chunk

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class EmbedderProtocol(Protocol):
    def embed_one(self, query: str) -> list[float]: ...


# One model per process. Loading is expensive and thread-safe via a lock.
_model: SentenceTransformer | None = None
_model_lock = threading.Lock()


def get_model(settings: Settings | None = None) -> SentenceTransformer:
    """Return the process-wide SentenceTransformer, loading it on first use."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                config = settings if settings is not None else get_settings()
                os.environ.setdefault("HF_HOME", config.hf_home)
                try:
                    from sentence_transformers import SentenceTransformer

                    _model = SentenceTransformer(config.embed_model, device="cpu")
                except Exception as exc:  # pragma: no cover - depends on model cache
                    raise CorpusError(
                        f"Failed to load embedding model {config.embed_model!r}: {exc}"
                    ) from exc
    return _model


def reset_model() -> None:
    """Drop the cached model. Used by tests that switch model settings."""
    global _model
    with _model_lock:
        _model = None


def encode(
    texts: Sequence[str],
    *,
    settings: Settings | None = None,
    batch_size: int | None = None,
) -> list[list[float]]:
    """Encode texts into L2-normalized MiniLM vectors as plain Python floats."""
    if not texts:
        return []
    config = settings if settings is not None else get_settings()
    model = get_model(config)
    try:
        raw = model.encode(
            list(texts),
            batch_size=batch_size
            if batch_size is not None
            else config.embed_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
    except Exception as exc:  # pragma: no cover - depends on model runtime
        raise CorpusError(f"Embedding encode failed: {exc}") from exc
    return [[float(value) for value in vector] for vector in raw]


def embed_one(query: str, *, settings: Settings | None = None) -> list[float]:
    vectors = encode([query], settings=settings)
    return vectors[0]


def embed_many(
    chunks: Sequence[Chunk], *, settings: Settings | None = None
) -> list[list[float]]:
    return encode([chunk.embed_text for chunk in chunks], settings=settings)


def embedding_dimension(*, settings: Settings | None = None) -> int:
    return len(embed_one("dimension probe", settings=settings))


async def aembed_one(query: str, *, settings: Settings | None = None) -> list[float]:
    """Async wrapper so callers never block the event loop on model inference."""
    return await asyncio.to_thread(embed_one, query, settings=settings)


async def aembed_many(
    chunks: Sequence[Chunk], *, settings: Settings | None = None
) -> list[list[float]]:
    return await asyncio.to_thread(embed_many, chunks, settings=settings)
