from __future__ import annotations

import re

# architecture.md §8.5: applied to the query only, never to stored text.
SYNONYM_MAP: dict[str, str] = {
    "ter": "expense ratio total expense ratio",
    "expense": "expense ratio total expense ratio",
    "exit": "exit load",
    "redemption charge": "exit load",
    "min sip": "minimum sip",
    "sip amount": "minimum sip",
    "lock in": "lock-in period",
    "lockin": "lock-in period",
    "risk": "riskometer risk level",
}

# Negative lookarounds avoid expanding a term that is already expanded, e.g.
# "exit load" must not become "exit load load".
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:ter|expense)\b(?!\s+ratio)", re.IGNORECASE),
        SYNONYM_MAP["expense"],
    ),
    (
        re.compile(r"\b(?:exit|redemption charge)\b(?!\s+load)", re.IGNORECASE),
        SYNONYM_MAP["exit"],
    ),
    (re.compile(r"\bmin\s+sip\b", re.IGNORECASE), SYNONYM_MAP["min sip"]),
    (
        re.compile(r"(?<!minimum )\bsip\s+amount\b", re.IGNORECASE),
        SYNONYM_MAP["sip amount"],
    ),
    (
        re.compile(
            r"\block\s+in\b(?!\s+period)|\blockin\b(?!\s+period)", re.IGNORECASE
        ),
        SYNONYM_MAP["lock in"],
    ),
    (re.compile(r"\brisk\b", re.IGNORECASE), SYNONYM_MAP["risk"]),
)


def expand_synonyms(text: str) -> str:
    """Lowercase, trim and expand query synonyms without touching corpus text."""
    value = " ".join(text.strip().lower().split())
    for pattern, replacement in _PATTERNS:
        value = pattern.sub(replacement, value)
    return value


def normalize_query(text: str) -> str:
    """Normalize a retrieval query before embedding."""
    return expand_synonyms(text)
