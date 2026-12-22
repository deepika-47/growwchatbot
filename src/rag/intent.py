"""Rules-first intent classification. No model call, no user text logged."""

from __future__ import annotations

import re
from enum import Enum


class Intent(str, Enum):
    FACT_LOOKUP = "fact_lookup"
    STATEMENT_HELP = "statement_help"
    ADVICE = "advice"
    PERFORMANCE = "performance"
    OUT_OF_SCOPE = "out_of_scope"
    GREETING = "greeting"
    CLARIFY = "clarify"
    PII_BLOCKED = "pii_blocked"


_ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bshould\s+i\b",
        r"\bbuy\b",
        r"\bsell\b",
        r"\bhold\b",
        r"\brecommend(?:ation)?s?\b",
        r"\bworth\s+it\b",
        r"\bgood\s+investment\b",
        r"\bbest\s+for\s+me\b",
        r"\bsuitable\s+for\s+me\b",
        r"\bportfolio\b",
        r"\basset\s+allocation\b",
    )
)
_PERFORMANCE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\breturns?\b",
        r"\bcagr\b",
        r"\bxirr\b",
        r"\bbest\s+performing\b",
        r"\bcompare\b",
        r"\boutperform\b",
    )
)
_STATEMENT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bstatements?\b",
        r"\bcapital\s+gains?\b",
        r"\bdownload\b",
        r"\bfolio\b",
    )
)
_FACT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bexpense\s+ratio\b",
        r"\bter\b",
        r"\bexit\s+load\b",
        r"\bsip\b",
        r"\bmin(?:imum)?\s+(?:sip|lump\s*sum|investment)\b",
        r"\blump\s*sum\b",
        r"\block[\s-]?in\b",
        r"\briskometer\b",
        r"\bbenchmark\b",
        r"\bcategory\b",
        r"\bplan\s+type\b",
        r"\baum\b",
        r"\bincorporat\w*\b",
        r"\bsponsor\b",
        r"\btrustee\b",
        r"\bhow\s+old\b",
        r"\bamc\s+age\b",
        r"\bhow\s+many\s+schemes\b",
        r"\bnumber\s+of\s+schemes\b",
        r"\bknown\s+as\b",
    )
)
_GREETING_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (r"\bhi\b", r"\bhello\b", r"\bhey\b")
)


def _matches(message: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(message) for pattern in patterns)


def classify(message: str) -> Intent:
    """Classify by ordered rules. Advice wins over any fact signal."""
    text = " ".join(message.strip().lower().split())
    if not text:
        return Intent.OUT_OF_SCOPE

    # Ordered by policy, not by frequency. Safety rules precede helpfulness.
    if _matches(text, _ADVICE_PATTERNS):
        return Intent.ADVICE
    if _matches(text, _PERFORMANCE_PATTERNS):
        return Intent.PERFORMANCE
    if _matches(text, _STATEMENT_PATTERNS):
        return Intent.STATEMENT_HELP
    if _matches(text, _FACT_PATTERNS):
        return Intent.FACT_LOOKUP
    if (
        len(text) <= 20
        and len(text.split()) <= 4
        and _matches(text, _GREETING_PATTERNS)
    ):
        return Intent.GREETING
    return Intent.OUT_OF_SCOPE
