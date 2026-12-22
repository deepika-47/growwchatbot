"""Deterministic degradation ladder when generation or validation fails."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.rag.compose import compose_answer
from src.rag.resolve import SchemeIndex, load_scheme_index
from src.rag.types import ChatResponse, Citation, ScoredChunk

FACT_CARD_SECTION = "Fact Card"

# Order matches the fact card produced by the ingestion stage. The question
# signals are deliberately local and deterministic: no model, no invention.
_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Expense Ratio", ("expense ratio", "ter")),
    ("Exit Load", ("exit load", "redemption charge")),
    ("Minimum SIP", ("sip", "minimum sip")),
    ("Minimum Lumpsum", ("lumpsum", "lump sum", "minimum investment")),
    ("Lock-in", ("lock-in", "lock in", "locking period")),
    ("Riskometer", ("riskometer", "risk level")),
    ("Benchmark", ("benchmark",)),
    ("Category", ("category",)),
    ("Plan Type", ("plan type", "direct plan")),
)
_META_LABELS = frozenset({"scheme", "name", "source url", "page type", "about"})


def _fact_card(
    chunks: Sequence[ScoredChunk], scheme_id: str | None
) -> ScoredChunk | None:
    for item in chunks:
        if item.chunk.section != FACT_CARD_SECTION:
            continue
        if scheme_id is not None and item.chunk.scheme_id != scheme_id:
            continue
        return item
    return None


def _lines(card: ScoredChunk) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in card.chunk.text.splitlines():
        if ":" not in raw:
            continue
        label, value = raw.split(":", 1)
        key = label.strip().lower()
        if key in _META_LABELS:
            continue
        if value.strip():
            values[key] = value.strip()
    return values


def _select_fact(question: str, values: dict[str, str]) -> tuple[str, str] | None:
    text = " ".join(question.lower().split())
    for label, signals in _FIELDS:
        if label.lower() in values and any(signal in text for signal in signals):
            return label, values[label.lower()]
    for label, _signals in _FIELDS:
        if label.lower() in values:
            return label, values[label.lower()]
    return None


def build_deterministic_answer(
    question: str,
    chunks: Sequence[ScoredChunk],
    scheme_id: str | None,
    meta: dict[str, Any] | None = None,
    *,
    index: SchemeIndex | None = None,
) -> ChatResponse:
    """Step 3 of the ladder: one verbatim fact-card value, one citation."""
    card = _fact_card(chunks, scheme_id)
    if card is None:
        return build_static_notice(scheme_id, meta, index=index)

    values = _lines(card)
    selected = _select_fact(question, values)
    if selected is None:
        return build_static_notice(scheme_id, meta, index=index)

    label, value = selected
    name = values.get("name") or card.chunk.scheme_name
    answer = f"The {label.lower()} for {name} is {value.rstrip('.')}."
    return compose_answer(
        answer,
        (card,),
        meta,
        citation_id=1,
        validator="fallback_fact_card",
    )


def build_static_notice(
    scheme_id: str | None,
    meta: dict[str, Any] | None = None,
    *,
    index: SchemeIndex | None = None,
) -> ChatResponse:
    """Step 4 of the ladder: no model text and no unverified fact."""
    registry = index if index is not None else load_scheme_index()
    ref = registry.by_id.get(scheme_id or "amc-hdfc") or registry.by_id["amc-hdfc"]
    details = dict(meta or {})
    details.update(validator="fallback_static", scheme_id=scheme_id)
    return ChatResponse(
        type="not_found",
        answer=(
            "Couldn't reach the source right now. You can check the official page."
        ),
        citation=Citation(title=ref.display_name, url=ref.url),
        last_updated=None,
        meta=details,
    )
