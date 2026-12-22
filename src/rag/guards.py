"""Input guards: PII detection, request limits and per-IP rate limiting."""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from re import Pattern

from src.config import Settings, get_settings
from src.errors import BadRequestError
from src.rag.types import GuardResult

# Ordered by specificity: the first match wins and only its name is returned.
_PATTERN_DEFS: tuple[tuple[str, str, int], ...] = (
    (
        "pan",
        r"(?<![A-Z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Z0-9])",
        re.IGNORECASE,
    ),
    ("aadhaar", r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)", 0),
    (
        "ifsc",
        r"(?<![A-Z0-9])[A-Z]{4}0[A-Z0-9]{6}(?![A-Z0-9])",
        re.IGNORECASE,
    ),
    (
        "email",
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        re.IGNORECASE,
    ),
    ("phone_in", r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)", 0),
    (
        "otp_context",
        (
            r"\b(?:otp|one[- ]time(?: password)?|verification code)\b"
            r"\s*(?:is|code|number)?\s*[:#]?\s*\d{6}\b"
        ),
        re.IGNORECASE,
    ),
    ("account_long", r"(?<!\d)\d{9,18}(?!\d)", 0),
)

PATTERNS: tuple[tuple[str, Pattern[str]], ...] = tuple(
    (name, re.compile(pattern, flags)) for name, pattern, flags in _PATTERN_DEFS
)

SECONDS_PER_MINUTE = 60.0


def scan(message: str) -> GuardResult:
    """Return only the pattern type on a hit, never the matched value."""
    for name, pattern in PATTERNS:
        if pattern.search(message):
            return GuardResult(blocked=True, pattern_type=name)
    return GuardResult(blocked=False, pattern_type=None)


def check_body_size(raw: bytes, settings: Settings | None = None) -> None:
    config = settings if settings is not None else get_settings()
    if len(raw) > config.max_body_bytes:
        raise BadRequestError("Request body is too large.")


def check_message(message: object, settings: Settings | None = None) -> str:
    """Validate and normalize a chat message without echoing its value."""
    config = settings if settings is not None else get_settings()
    if not isinstance(message, str):
        raise BadRequestError("Message must be a string.")
    trimmed = message.strip()
    if not trimmed:
        raise BadRequestError("Message must not be empty.")
    if len(trimmed) > config.max_message_chars:
        raise BadRequestError("Message is too long.")
    return trimmed


@dataclass
class _Bucket:
    tokens: float
    updated: float


class RateLimiter:
    """In-memory token bucket keyed by IP, bounded by an LRU."""

    def __init__(
        self,
        capacity: int,
        max_keys: int,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.capacity = float(capacity)
        self.max_keys = max_keys
        self._now = clock if clock is not None else time.monotonic
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()

    @classmethod
    def from_settings(cls, settings: Settings) -> RateLimiter:
        return cls(settings.rate_limit_per_min, settings.rate_limit_max_keys)

    def allow(self, key: str) -> bool:
        now = self._now()
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(tokens=self.capacity, updated=now)
            self._buckets[key] = bucket
        else:
            self._buckets.move_to_end(key)
        elapsed = max(0.0, now - bucket.updated)
        refill = elapsed * self.capacity / SECONDS_PER_MINUTE
        bucket.tokens = min(self.capacity, bucket.tokens + refill)
        bucket.updated = now
        allowed = bucket.tokens >= 1.0
        if allowed:
            bucket.tokens -= 1.0
        while len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)
        return allowed

    def reset(self) -> None:
        self._buckets.clear()
