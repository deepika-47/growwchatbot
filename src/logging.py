from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any, TextIO

from src.config import get_settings

# Only these keys may appear in a structured log line. Anything else is dropped
# before the record is emitted, so message text can never reach the logs.
ALLOWED_KEYS = frozenset(
    {
        "ts",
        "level",
        "event",
        "request_id",
        "route",
        "intent",
        "scheme_id",
        "resolution_source",
        "top_score",
        "chunk_ids",
        "retrieved",
        "validator",
        "regenerated",
        "latency_ms",
        "ttft_ms",
        "model",
        "tokens_in",
        "tokens_out",
        "status",
        "pattern_type",
    }
)

_RESERVED = frozenset({"ts", "level", "event"})
_NEVER_LOG = frozenset(
    {
        "message",
        "msg",
        "question",
        "answer",
        "query",
        "text",
        "email",
        "phone",
        "pan",
        "aadhaar",
        "ip",
        "user_agent",
    }
)


class AllowlistFormatter(logging.Formatter):
    """JSON formatter that serialises allowlisted fields only."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname.lower(),
            "event": getattr(record, "event", record.name),
        }
        for key in sorted(ALLOWED_KEYS - _RESERVED):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        for key in _NEVER_LOG:
            payload.pop(key, None)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging(
    level: str | None = None, *, stream: TextIO | None = None
) -> None:
    """Install a single structured handler and remove any previous handlers."""
    resolved = level if level is not None else get_settings().log_level
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(AllowlistFormatter())
    root.addHandler(handler)
    root.setLevel(logging.getLevelName(resolved.upper()))

    # Uvicorn's plain-text access log bypasses the structured formatter.
    logging.getLogger("uvicorn.access").disabled = True


def log_event(
    logger: logging.Logger,
    event: str,
    level: int = logging.INFO,
    **fields: object,
) -> None:
    """Log a fixed event name with allowlisted fields only.

    The event name MUST be a constant (e.g. "chat_request"), never user input.
    """
    safe = {
        key: value
        for key, value in fields.items()
        if key in ALLOWED_KEYS and key not in _RESERVED and key not in _NEVER_LOG
    }
    logger.log(level, event, extra={"event": event, **safe})
