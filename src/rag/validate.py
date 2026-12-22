"""Seven ordered output validators (architecture.md §8.8).

The validator never rewrites user-visible text itself. It returns an action
that the pipeline applies: regenerate once, refuse, fall back, or accept with
a server-side citation override.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from src.rag.guards import scan
from src.rag.resolve import load_scheme_index
from src.rag.types import GeneratedAnswer, ScoredChunk

PROTECTED = {"e.g.", "i.e.", "Rs.", "p.a."}
MAX_SENTENCES = 3
MAX_CITATION_ID = 4

ValidationAction = Literal[
    "pass", "regenerate", "refuse_advice", "refuse_pii", "fallback"
]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_DECIMAL_DOT = re.compile(r"(?<=\d)\.(?=\d)")
_NUMERIC = re.compile(r"₹?\d[\d,]*\.?\d*\s*%?")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_ADVICE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\byou\s+should\b",
        r"\brecommend(?:s|ed|ing|ation|ations)?\b",
        r"\bbest\b",
        r"\bguaranteed\b",
        r"\brisk[\s-]?free\b",
        r"\bwill\s+give\b",
        r"\bassured\b",
    )
)


def sentence_count(text: str) -> int:
    """Count sentences without splitting decimals or common abbreviations."""
    value = text
    for abbreviation in PROTECTED:
        value = value.replace(abbreviation, abbreviation.replace(".", "<DOT>"))
    value = _DECIMAL_DOT.sub("<DOT>", value)
    parts = [part for part in _SENTENCE_SPLIT.split(value) if part.strip()]
    return len(parts)


def _normalize_numeric(value: str) -> str:
    normalized = re.sub(
        r"\s+", "", re.sub(r"[,%?\u20b9]|rs\.", "", value, flags=re.IGNORECASE)
    )
    # Treat sentence-final punctuation as non-numeric (e.g. "84." -> "84").
    if normalized.endswith(".") and not re.search(r"\d+\.\d+$", normalized):
        normalized = normalized[:-1]
    return normalized


def numerics(text: str) -> set[str]:
    """Extract numeric claims with punctuation normalized away."""
    return {
        normalized
        for match in _NUMERIC.finditer(text)
        if (normalized := _normalize_numeric(match.group(0)))
    }


@dataclass(frozen=True)
class ValidationOutcome:
    ok: bool
    action: ValidationAction
    check: str
    violation: str
    citation_id: int
    footer: str | None = None
    repairs: tuple[str, ...] = ()


def _outcome(
    *,
    action: ValidationAction,
    check: str,
    violation: str,
    citation_id: int,
    footer: str | None = None,
    repairs: tuple[str, ...] = (),
) -> ValidationOutcome:
    return ValidationOutcome(
        ok=action == "pass",
        action=action,
        check=check,
        violation=violation,
        citation_id=citation_id,
        footer=footer,
        repairs=repairs,
    )


def _has_advice_token(text: str) -> bool:
    return any(pattern.search(text) for pattern in _ADVICE_PATTERNS)


def validate_answer(
    answer: GeneratedAnswer,
    chunks: Sequence[ScoredChunk],
    *,
    allowed_urls: frozenset[str] | None = None,
    context_text: str | None = None,
) -> ValidationOutcome:
    """Run the seven checks in order, short-circuiting on a hard failure.

    Check 3 is a server-side repair rather than a user-visible failure: an
    untrusted URL is replaced by the first whitelisted chunk's URL. Check 7 is
    also server-side: the footer is derived from the cited chunk's metadata.
    """
    text = answer.answer.strip()
    requested_id = answer.citation_id

    # 1. Sentence count.
    count = sentence_count(text)
    if count > MAX_SENTENCES:
        return _outcome(
            action="regenerate",
            check="sentence_count",
            violation=(
                f"Previous answer had {count} sentences. Use at most {MAX_SENTENCES}."
            ),
            citation_id=requested_id,
        )

    # 2. Citation present and resolvable to a rendered context block.
    if isinstance(requested_id, bool) or not 1 <= requested_id <= min(
        MAX_CITATION_ID, len(chunks)
    ):
        return _outcome(
            action="regenerate",
            check="citation_id",
            violation=(
                f"Previous answer had an invalid citation_id. Use an integer "
                f"from 1 to {min(MAX_CITATION_ID, len(chunks))}."
            ),
            citation_id=requested_id,
        )

    allowed = allowed_urls
    if allowed is None:
        index = load_scheme_index()
        allowed = frozenset(ref.url for ref in index.schemes if ref.url)

    # 3. Citation whitelist. Override with the top whitelisted chunk.
    repairs: tuple[str, ...] = ()
    citation_id = requested_id
    cited = chunks[citation_id - 1]
    if cited.chunk.source_url not in allowed:
        trusted = [
            index
            for index, item in enumerate(chunks, start=1)
            if item.chunk.source_url in allowed
        ]
        if not trusted:
            return _outcome(
                action="fallback",
                check="citation_whitelist",
                violation="No whitelisted source is available.",
                citation_id=citation_id,
            )
        citation_id = trusted[0]
        cited = chunks[citation_id - 1]
        repairs = ("citation_whitelist",)

    # 4. Advice leakage converts to a refusal; it is never regenerated.
    if _has_advice_token(text):
        return _outcome(
            action="refuse_advice",
            check="advice_tokens",
            violation="The answer contained advice language.",
            citation_id=citation_id,
            repairs=repairs,
        )

    # 5. Numeric grounding: every numeric claim must exist in the context.
    context = (
        context_text
        if context_text is not None
        else " ".join(item.chunk.text for item in chunks)
    )
    missing = numerics(text) - numerics(context)
    if missing:
        return _outcome(
            action="regenerate",
            check="numeric_grounding",
            violation=(
                "Previous answer used a number not present in the context. "
                "Copy numbers exactly."
            ),
            citation_id=citation_id,
            repairs=repairs,
        )

    # 6. PII echo: discard the model text and refuse.
    echoed = scan(text)
    if echoed.blocked:
        return _outcome(
            action="refuse_pii",
            check="pii_echo",
            violation="The answer echoed personal information.",
            citation_id=citation_id,
            repairs=repairs,
        )

    # 7. Footer is always generated by the server, never by the model.
    fetched_at = cited.chunk.fetched_at
    if not _DATE.match(fetched_at):
        return _outcome(
            action="fallback",
            check="footer",
            violation="The cited chunk has no usable freshness date.",
            citation_id=citation_id,
            repairs=repairs,
        )

    return _outcome(
        action="pass",
        check="footer",
        violation="",
        citation_id=citation_id,
        footer=fetched_at[:10],
        repairs=repairs,
    )
