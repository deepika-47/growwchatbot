"""Small answer LRU for repeated factual questions."""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace

from src.config import Settings
from src.rag.types import ChatResponse


@dataclass(frozen=True)
class CacheEntry:
    response: ChatResponse
    expires_at: float


def normalize_question(question: str) -> str:
    return " ".join(re.sub(r"[^\w\s]+", " ", question.lower()).split())


class AnswerCache:
    """TTL cache keyed by normalized question plus resolved scheme ID."""

    def __init__(
        self,
        max_size: int,
        ttl_s: int,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_size = max_size
        self.ttl_s = float(ttl_s)
        self._clock = clock if clock is not None else time.monotonic
        self._entries: OrderedDict[tuple[str, str], CacheEntry] = OrderedDict()

    @classmethod
    def from_settings(cls, settings: Settings) -> AnswerCache:
        return cls(settings.answer_cache_size, settings.answer_cache_ttl_s)

    @staticmethod
    def key(question: str, scheme_id: str | None) -> tuple[str, str]:
        return (scheme_id or "", normalize_question(question))

    def get(self, question: str, scheme_id: str | None) -> ChatResponse | None:
        key = self.key(question, scheme_id)
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expires_at <= self._clock():
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return entry.response

    def put(self, question: str, scheme_id: str | None, response: ChatResponse) -> None:
        key = self.key(question, scheme_id)
        stored = replace(response, meta=dict(response.meta or {}))
        self._entries[key] = CacheEntry(
            response=stored, expires_at=self._clock() + self.ttl_s
        )
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
