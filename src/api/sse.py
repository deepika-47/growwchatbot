"""Server-sent event framing with one guaranteed terminal event."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from src.rag.types import StreamEvent

TERMINAL_EVENTS = frozenset({"done", "error"})
REPLACE_EVENT = "replace"


def encode_event(event: StreamEvent) -> str:
    data = json.dumps(event.data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event.name}\ndata: {data}\n\n"


async def frame(events: AsyncIterator[StreamEvent]) -> AsyncIterator[str]:
    """Validate ordering while framing: meta first, one terminal event last.

    P8 late validation may correct already-streamed text once with ``replace``.
    A second replacement is a server bug and fails closed before it is framed.
    """
    first = True
    terminal_seen = False
    replace_seen = False
    async for event in events:
        if first and event.name != "meta":
            raise RuntimeError("First SSE event must be meta.")
        if terminal_seen:
            raise RuntimeError("SSE stream emitted more than one terminal event.")
        if event.name == REPLACE_EVENT:
            if replace_seen:
                raise RuntimeError("SSE stream emitted more than one replace event.")
            replace_seen = True
        first = False
        if event.name in TERMINAL_EVENTS:
            terminal_seen = True
        yield encode_event(event)
    if not terminal_seen:
        yield encode_event(
            StreamEvent("error", {"code": "INTERNAL", "message": "Stream ended early."})
        )
