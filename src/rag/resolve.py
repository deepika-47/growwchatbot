from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from src.errors import CorpusError
from src.rag.types import Resolution

DEFAULT_SCHEMES_PATH = Path("data/schemes.json")
FUZZY_ACCEPT = 80
AMBIGUITY_MARGIN = 5


@dataclass(frozen=True)
class SchemeRef:
    scheme_id: str
    display_name: str
    short_name: str
    aliases: tuple[str, ...]
    url: str = ""


@dataclass(frozen=True)
class SchemeIndex:
    schemes: tuple[SchemeRef, ...]
    by_id: dict[str, SchemeRef]
    alias_index: tuple[tuple[str, str], ...]

    def lookup_alias(self, text: str) -> SchemeRef | None:
        normalized = " ".join(text.lower().split())
        for alias, scheme_id in self.alias_index:
            pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
            if re.search(pattern, normalized):
                return self.by_id[scheme_id]
        return None


def load_scheme_index(path: str | Path = DEFAULT_SCHEMES_PATH) -> SchemeIndex:
    """Load the locked scheme registry without importing the ingestion stack."""
    scheme_path = Path(path)
    try:
        payload: Any = json.loads(scheme_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusError(f"Cannot read scheme registry: {scheme_path}") from exc

    records = payload.get("schemes") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise CorpusError("data/schemes.json must contain a 'schemes' list")

    schemes: list[SchemeRef] = []
    by_id: dict[str, SchemeRef] = {}
    alias_owner: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            raise CorpusError("Each scheme record must be a mapping")
        required = ("scheme_id", "display_name", "short_name", "aliases", "url")
        if any(key not in record for key in required):
            raise CorpusError("Scheme record is missing a required field")
        scheme_id = str(record["scheme_id"])
        if scheme_id in by_id:
            raise CorpusError(f"Duplicate scheme_id in registry: {scheme_id}")
        aliases = record["aliases"]
        if not isinstance(aliases, list) or not all(
            isinstance(alias, str) and alias.strip() for alias in aliases
        ):
            raise CorpusError(f"Scheme {scheme_id}: aliases must be non-empty strings")

        normalized_aliases = tuple(
            " ".join(str(alias).lower().split()) for alias in aliases
        )
        for alias in normalized_aliases:
            existing = alias_owner.get(alias)
            if existing is not None and existing != scheme_id:
                raise CorpusError(f"Alias {alias!r} maps to multiple schemes")
            alias_owner[alias] = scheme_id

        scheme = SchemeRef(
            scheme_id=scheme_id,
            display_name=str(record["display_name"]),
            short_name=str(record["short_name"]),
            aliases=normalized_aliases,
            url=str(record["url"]),
        )
        schemes.append(scheme)
        by_id[scheme_id] = scheme

    alias_index = tuple(
        sorted(
            ((alias, scheme_id) for alias, scheme_id in alias_owner.items()),
            key=lambda pair: len(pair[0]),
            reverse=True,
        )
    )
    return SchemeIndex(schemes=tuple(schemes), by_id=by_id, alias_index=alias_index)


def _fuzzy_score(text: str, scheme: SchemeRef) -> float:
    return float(
        max(
            fuzz.token_set_ratio(text, scheme.display_name.lower()),
            fuzz.token_set_ratio(text, scheme.short_name.lower()),
        )
    )


def resolve_scheme(
    query: str,
    *,
    last_scheme_id: str | None = None,
    index: SchemeIndex | None = None,
    index_path: str | Path = DEFAULT_SCHEMES_PATH,
) -> Resolution:
    """Resolve a scheme signal from a query, with an optional session fallback."""
    schemes = index if index is not None else load_scheme_index(index_path)
    text = " ".join(query.strip().lower().split())

    if text:
        alias = schemes.lookup_alias(text)
        if alias is not None:
            return Resolution(alias.scheme_id, 1.0, [], "alias")

        accepted = [
            (scheme.scheme_id, _fuzzy_score(text, scheme)) for scheme in schemes.schemes
        ]
        accepted = [
            (scheme_id, score) for scheme_id, score in accepted if score >= FUZZY_ACCEPT
        ]
        if accepted:
            accepted.sort(key=lambda pair: (-pair[1], pair[0]))
            best_score = accepted[0][1]
            candidates = [
                scheme_id
                for scheme_id, score in accepted
                if best_score - score <= AMBIGUITY_MARGIN
            ]
            if len(candidates) == 1:
                return Resolution(candidates[0], best_score / 100, [], "fuzzy")
            return Resolution(None, best_score / 100, candidates, "fuzzy")

    if last_scheme_id is not None and last_scheme_id in schemes.by_id:
        return Resolution(last_scheme_id, 1.0, [], "session")
    return Resolution(None, 0.0, [], "none")
