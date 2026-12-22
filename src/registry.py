from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from src.errors import CorpusError
from src.ingest.corpus import SOURCE_URLS, load_corpus

DEFAULT_REGISTRY = Path("data/schemes.json")


@dataclass(frozen=True)
class SchemeRecord:
    scheme_id: str
    display_name: str
    short_name: str
    category: str
    page_type: Literal["amc", "scheme"]
    url: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class Registry:
    schemes: tuple[SchemeRecord, ...]
    by_id: dict[str, SchemeRecord]
    _alias_index: tuple[tuple[str, str], ...]

    def lookup_alias(self, text: str) -> SchemeRecord | None:
        """Return the first scheme whose alias appears as a whole phrase."""
        normalized = " ".join(text.lower().split())
        for alias, scheme_id in self._alias_index:
            pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
            if re.search(pattern, normalized):
                return self.by_id[scheme_id]
        return None

    def all_urls(self) -> tuple[str, ...]:
        return tuple(scheme.url for scheme in self.schemes)


@lru_cache(maxsize=1)
def load_registry(path: str | Path = DEFAULT_REGISTRY) -> Registry:
    """Load and validate the scheme registry against the locked corpus."""
    registry_path = Path(path)
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusError(f"Cannot read scheme registry: {registry_path}") from exc
    records = payload.get("schemes") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise CorpusError("data/schemes.json must contain a 'schemes' list")

    required = (
        "scheme_id",
        "display_name",
        "short_name",
        "category",
        "page_type",
        "url",
        "aliases",
    )
    schemes: list[SchemeRecord] = []
    by_id: dict[str, SchemeRecord] = {}
    alias_owner: dict[str, str] = {}

    for record in records:
        if not isinstance(record, dict):
            raise CorpusError("Each scheme record must be a mapping")
        missing = [key for key in required if key not in record]
        if missing:
            raise CorpusError(f"Scheme record missing fields: {missing}")
        scheme_id = str(record["scheme_id"])
        url = str(record["url"])
        page_type = str(record["page_type"])
        aliases = record["aliases"]
        if not isinstance(aliases, list) or not all(
            isinstance(alias, str) and alias.strip() for alias in aliases
        ):
            raise CorpusError(f"Scheme {scheme_id}: aliases must be non-empty strings")
        if page_type not in {"amc", "scheme"}:
            raise CorpusError(f"Scheme {scheme_id}: invalid page_type {page_type!r}")
        if scheme_id in by_id:
            raise CorpusError(f"Duplicate scheme_id in registry: {scheme_id}")
        if url not in SOURCE_URLS:
            raise CorpusError(f"Scheme {scheme_id}: URL is outside the locked corpus")

        normalized_aliases = tuple(" ".join(alias.lower().split()) for alias in aliases)
        for alias in normalized_aliases:
            if alias in alias_owner and alias_owner[alias] != scheme_id:
                raise CorpusError(
                    f"Alias {alias!r} maps to both {alias_owner[alias]} and {scheme_id}"
                )
            alias_owner[alias] = scheme_id

        scheme = SchemeRecord(
            scheme_id=scheme_id,
            display_name=str(record["display_name"]),
            short_name=str(record["short_name"]),
            category=str(record["category"]),
            page_type=page_type,  # type: ignore[arg-type]
            url=url,
            aliases=normalized_aliases,
        )
        schemes.append(scheme)
        by_id[scheme_id] = scheme

    manifest_ids = frozenset(entry.scheme_id for entry in load_corpus())
    if frozenset(by_id) != manifest_ids:
        raise CorpusError("Registry scheme_ids do not match corpus.yaml")

    alias_index = tuple(
        sorted(
            ((alias, scheme_id) for alias, scheme_id in alias_owner.items()),
            key=lambda pair: len(pair[0]),
            reverse=True,
        )
    )
    return Registry(schemes=tuple(schemes), by_id=by_id, _alias_index=alias_index)
