"""Minimal session state: scheme continuity only, never a transcript."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from src.config import Settings


@dataclass(frozen=True)
class SessionState:
    session_id: str
    last_scheme_id: str | None
    last_intent: str | None
    turn_count: int
    last_seen: datetime


class SessionStore:
    """Bounded LRU with a lazily enforced 30-minute TTL and 60s sweeps."""

    SWEEP_INTERVAL_S = 60.0

    def __init__(
        self,
        max_entries: int,
        ttl_min: int,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_entries = max_entries
        self.ttl = timedelta(minutes=ttl_min)
        self._clock = clock if clock is not None else time.time
        self._entries: OrderedDict[str, SessionState] = OrderedDict()
        self._last_sweep = self._clock()

    @classmethod
    def from_settings(cls, settings: Settings) -> SessionStore:
        return cls(settings.session_max, settings.session_ttl_min)

    def _as_datetime(self, timestamp: float) -> datetime:
        return datetime.fromtimestamp(timestamp, tz=UTC)

    def _maybe_sweep(self, now: float) -> None:
        if now - self._last_sweep >= self.SWEEP_INTERVAL_S:
            self.sweep(now)

    def sweep(self, now: float | None = None) -> int:
        """Drop expired sessions and return the number removed."""
        current = self._clock() if now is None else now
        cutoff = self._as_datetime(current) - self.ttl
        expired = [
            key for key, state in self._entries.items() if state.last_seen < cutoff
        ]
        for key in expired:
            self._entries.pop(key, None)
        self._last_sweep = current
        return len(expired)

    def get(self, session_id: str | None) -> SessionState | None:
        if not session_id:
            return None
        now = self._clock()
        self._maybe_sweep(now)
        state = self._entries.get(session_id)
        if state is None:
            return None
        if self._as_datetime(now) - state.last_seen >= self.ttl:
            self._entries.pop(session_id, None)
            return None
        self._entries.move_to_end(session_id)
        return state

    def record(
        self,
        session_id: str | None,
        *,
        scheme_id: str | None,
        intent: str | None,
    ) -> None:
        if not session_id:
            return
        now = self._clock()
        self._maybe_sweep(now)
        previous = self._entries.get(session_id)
        state = SessionState(
            session_id=session_id,
            last_scheme_id=scheme_id,
            last_intent=intent,
            turn_count=1 if previous is None else previous.turn_count + 1,
            last_seen=self._as_datetime(now),
        )
        self._entries[session_id] = state
        self._entries.move_to_end(session_id)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)
