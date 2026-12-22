from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from src.rag.context import PromptContext


@dataclass(frozen=True)
class Section:
    heading: str
    level: int
    text: str


@dataclass(frozen=True)
class CorpusEntry:
    slug: str
    scheme_id: str
    url: str
    page_type: Literal["amc", "scheme"]
    expected_facts: tuple[str, ...]
    selectors: dict[str, str]


@dataclass(frozen=True)
class ParsedPage:
    entry: CorpusEntry
    source_title: str
    fetched_at: str
    content_hash: str
    sections: tuple[Section, ...]
    facts: dict[str, str | None]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    scheme_id: str
    scheme_name: str
    page_type: Literal["amc", "scheme"]
    section: str
    text: str
    embed_text: str
    source_url: str
    source_title: str
    fetched_at: str
    content_hash: str
    chunk_index: int
    token_count: int


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    # Internal only: returned by Chroma so MMR never re-encodes documents.
    vector: tuple[float, ...] = ()


@dataclass(frozen=True)
class GuardResult:
    blocked: bool
    pattern_type: str | None


@dataclass(frozen=True)
class Resolution:
    scheme_id: str | None
    confidence: float
    candidates: list[str]
    source: Literal["alias", "fuzzy", "session", "none"]


@dataclass(frozen=True)
class GeneratedAnswer:
    answer: str
    citation_id: int
    refused: bool
    confidence: float
    refusal_reason: str | None = None


@dataclass(frozen=True)
class Citation:
    title: str
    url: str


@dataclass(frozen=True)
class ChatResponse:
    type: Literal[
        "answer", "refusal", "clarification", "pii_blocked", "not_found", "error"
    ]
    answer: str
    citation: Citation | None = None
    last_updated: str | None = None
    meta: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "answer": self.answer,
            "citation": asdict(self.citation) if self.citation is not None else None,
            "last_updated": self.last_updated,
            "meta": dict(self.meta or {}),
        }


@dataclass(frozen=True)
class StreamEvent:
    name: Literal["meta", "token", "citation", "footer", "replace", "done", "error"]
    data: dict[str, Any]


class Retriever(Protocol):
    def retrieve(
        self, query: str, scheme_id: str | None, k: int = 4
    ) -> list[ScoredChunk]: ...


class Generator(Protocol):
    async def generate(self, prompt: PromptContext) -> GeneratedAnswer: ...

    def stream(self, prompt: PromptContext) -> AsyncIterator[str]: ...
