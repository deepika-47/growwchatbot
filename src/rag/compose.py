"""Build final response payloads. Only server code resolves citation URLs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.rag.intent import Intent
from src.rag.resolve import SchemeIndex, load_scheme_index
from src.rag.types import ChatResponse, Citation, GeneratedAnswer, ScoredChunk

SEBI_EDUCATION_URL = "https://investor.sebi.gov.in/"

PII_ANSWER = (
    "I can't accept personal or account information. Please ask your question "
    "without PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers."
)
ADVICE_ANSWER = (
    "I can only share factual details from official HDFC Mutual Fund scheme pages, "
    "so I can't recommend whether to buy, sell, or hold. You can read SEBI's "
    f"investor education material here: {SEBI_EDUCATION_URL}"
)
OUT_OF_SCOPE_ANSWER = (
    "I answer factual questions about HDFC Mutual Fund schemes only — for example "
    "expense ratio, exit load, minimum SIP, lock-in, riskometer, benchmark, or "
    "statement downloads."
)
STATEMENT_HELP_ANSWER = (
    "Statement download steps aren't in my current sources. You can check the "
    "official page: "
)
EXAMPLE_QUESTIONS = (
    "expense ratio of Flexi Cap",
    "exit load of ELSS",
    "benchmark of Mid Cap",
)
GREETING_ANSWER = (
    "Hi. Ask a factual question about HDFC Mutual Fund schemes, for example: "
    + ", ".join(EXAMPLE_QUESTIONS)
    + "."
)


@lru_cache(maxsize=1)
def _index() -> SchemeIndex:
    return load_scheme_index()


def _date(value: str) -> str | None:
    return value[:10] if value else None


@lru_cache(maxsize=8)
def _page_date(scheme_id: str) -> str | None:
    """Read the frozen fetch date for link-out responses without fetching."""
    path = Path("data/processed") / f"{scheme_id}.json"
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = payload.get("fetched_at") if isinstance(payload, dict) else None
    return _date(value) if isinstance(value, str) else None


def _allowed_urls(index: SchemeIndex) -> frozenset[str]:
    return frozenset(ref.url for ref in index.schemes if ref.url)


def _official_url(scheme_id: str | None, index: SchemeIndex | None = None) -> str:
    registry = index if index is not None else _index()
    if scheme_id is not None and scheme_id in registry.by_id:
        record = registry.by_id[scheme_id]
        if record.url:
            return record.url
    return registry.by_id["amc-hdfc"].url


def _short_names(
    scheme_ids: Sequence[str], index: SchemeIndex | None = None
) -> list[str]:
    registry = index if index is not None else _index()
    names = [
        registry.by_id[scheme_id].short_name
        for scheme_id in scheme_ids
        if scheme_id in registry.by_id
    ]
    return names or [scheme.short_name for scheme in registry.schemes]


def _meta(meta: dict[str, Any] | None, **updates: Any) -> dict[str, Any]:
    result = dict(meta or {})
    result.update(updates)
    return result


def compose_answer(
    generated: GeneratedAnswer | str,
    chunks: Sequence[ScoredChunk],
    meta: dict[str, Any] | None = None,
    *,
    citation_id: int | None = None,
    validator: str = "pass",
) -> ChatResponse:
    """Attach a whitelisted URL and freshness date from retrieved chunk metadata."""
    if not chunks:
        return compose_not_found(None, meta)

    index = _index()
    allowed = _allowed_urls(index)
    valid = [item for item in chunks if item.chunk.source_url in allowed]
    if not valid:
        # Fail closed: never emit a URL outside the locked five-page corpus.
        return compose_not_found(chunks[0].chunk.scheme_id or None, meta)

    answer = generated.answer if isinstance(generated, GeneratedAnswer) else generated
    requested = citation_id
    if isinstance(generated, GeneratedAnswer) and requested is None:
        requested = generated.citation_id
    offset = requested - 1 if requested is not None and requested >= 1 else 0
    cited = chunks[offset] if 0 <= offset < len(chunks) else chunks[0]
    valid_ids = {item.chunk.chunk_id for item in valid}
    if cited.chunk.chunk_id not in valid_ids:
        cited = valid[0]

    chunk_ids = [item.chunk.chunk_id for item in chunks]
    final_meta = _meta(
        meta,
        validator=validator,
        chunks=chunk_ids,
        top_score=round(chunks[0].score, 4),
    )
    return ChatResponse(
        type="answer",
        answer=answer.strip(),
        citation=Citation(
            title=cited.chunk.source_title or cited.chunk.scheme_name,
            url=cited.chunk.source_url,
        ),
        last_updated=_date(cited.chunk.fetched_at),
        meta=final_meta,
    )


def compose_refusal(
    intent: Intent,
    meta: dict[str, Any] | None = None,
    *,
    scheme_id: str | None = None,
    index: SchemeIndex | None = None,
) -> ChatResponse:
    citation: Citation | None = None
    last_updated: str | None = None
    if intent is Intent.ADVICE:
        answer = ADVICE_ANSWER
    elif intent is Intent.PERFORMANCE:
        registry = index if index is not None else _index()
        ref = registry.by_id.get(scheme_id or "amc-hdfc") or registry.by_id["amc-hdfc"]
        answer = (
            "I don't provide return comparisons or performance claims. The scheme's "
            f"official page has the latest published data: {ref.url}"
        )
        citation = Citation(title=ref.display_name, url=ref.url)
        last_updated = _page_date(ref.scheme_id)
    else:
        answer = OUT_OF_SCOPE_ANSWER
    return ChatResponse(
        type="refusal",
        answer=answer,
        citation=citation,
        last_updated=last_updated,
        meta=_meta(meta, intent=intent.value, scheme_id=scheme_id, validator="n/a"),
    )


def compose_statement_help(
    meta: dict[str, Any] | None = None,
    *,
    index: SchemeIndex | None = None,
) -> ChatResponse:
    """Q1 default: link out to the official AMC page, never invent steps."""
    registry = index if index is not None else _index()
    ref = registry.by_id["amc-hdfc"]
    return ChatResponse(
        type="not_found",
        answer=STATEMENT_HELP_ANSWER + ref.url,
        citation=Citation(title=ref.display_name, url=ref.url),
        last_updated=_page_date(ref.scheme_id),
        meta=_meta(
            meta,
            intent=Intent.STATEMENT_HELP.value,
            scheme_id=ref.scheme_id,
            validator="n/a",
        ),
    )


def compose_pii_block(meta: dict[str, Any] | None = None) -> ChatResponse:
    return ChatResponse(
        type="pii_blocked",
        answer=PII_ANSWER,
        meta=_meta(meta, intent=Intent.PII_BLOCKED.value, validator="n/a"),
    )


def compose_clarification(
    candidates: Sequence[str],
    meta: dict[str, Any] | None = None,
) -> ChatResponse:
    names = _short_names(candidates)
    listing = (
        ", ".join(names[:-1]) + f", or {names[-1]}"
        if len(names) > 1
        else (names[0] if names else "the available schemes")
    )
    return ChatResponse(
        type="clarification",
        answer=f"Which scheme do you mean: {listing}?",
        meta=_meta(meta, intent=Intent.CLARIFY.value, validator="n/a"),
    )


def compose_not_found(
    scheme_id: str | None, meta: dict[str, Any] | None = None
) -> ChatResponse:
    return ChatResponse(
        type="not_found",
        answer=(
            "That detail isn't in my current sources. You can check the official "
            f"page: {_official_url(scheme_id)}"
        ),
        meta=_meta(meta, scheme_id=scheme_id, validator="n/a"),
    )


def compose_greeting(meta: dict[str, Any] | None = None) -> ChatResponse:
    return ChatResponse(
        type="answer",
        answer=GREETING_ANSWER,
        meta=_meta(meta, intent=Intent.GREETING.value, validator="n/a"),
    )
