from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import yaml

from src.errors import CorpusError
from src.rag.types import CorpusEntry

DEFAULT_CORPUS = Path("corpus.yaml")
DEFAULT_SCHEMES = Path("data/schemes.json")

# Hardcoded whitelist of allowed page paths. Hosts and full URLs are never
# duplicated in source code; they come only from corpus.yaml and schemes.json.
ALLOWED_PATHS = frozenset(
    {
        "/mutual-funds/amc/hdfc-mutual-funds",
        "/mutual-funds/hdfc-large-cap-fund-direct-growth",
        "/mutual-funds/hdfc-equity-fund-direct-growth",
        "/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        "/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    }
)

SCHEME_FACTS = frozenset(
    {
        "expense_ratio",
        "exit_load",
        "min_sip",
        "min_lumpsum",
        "lock_in",
        "riskometer",
        "benchmark",
        "category",
        "plan_type",
    }
)


def _registry_data(path: Path) -> tuple[dict[str, str], frozenset[str]]:
    """Return {scheme_id: url} and the set of all registry URLs."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusError(f"Cannot read scheme registry: {path}") from exc
    records = payload.get("schemes") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise CorpusError("data/schemes.json must contain a 'schemes' list")

    by_id: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            raise CorpusError("Each scheme record must be a mapping")
        scheme_id = record.get("scheme_id")
        url = record.get("url")
        if not isinstance(scheme_id, str) or not scheme_id:
            raise CorpusError("Each scheme record needs a non-empty scheme_id")
        if not isinstance(url, str) or not url:
            raise CorpusError(f"Scheme {scheme_id} needs a non-empty url")
        if scheme_id in by_id:
            raise CorpusError(f"Duplicate scheme_id in registry: {scheme_id}")
        by_id[scheme_id] = url
    return by_id, frozenset(by_id.values())


@lru_cache(maxsize=8)
def load_corpus(
    path: str | Path = DEFAULT_CORPUS,
    schemes_path: str | Path = DEFAULT_SCHEMES,
) -> tuple[CorpusEntry, ...]:
    """Load and validate the locked manifest. No network access."""
    manifest = Path(path)
    try:
        data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CorpusError(f"Cannot read corpus manifest: {manifest}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise CorpusError("corpus.yaml must contain an 'entries' list")
    raw_entries = data["entries"]
    if len(raw_entries) != len(ALLOWED_PATHS):
        raise CorpusError(
            f"Expected exactly {len(ALLOWED_PATHS)} corpus entries, found {len(raw_entries)}"
        )

    registry_by_id, registry_urls = _registry_data(Path(schemes_path))
    hosts = {urlparse(url).hostname for url in registry_urls}
    if len(hosts) != 1 or None in hosts:
        raise CorpusError("All registry URLs must share one valid host")
    expected_host = next(iter(hosts))

    entries: list[CorpusEntry] = []
    slugs: set[str] = set()
    scheme_ids: set[str] = set()
    urls: set[str] = set()

    for index, raw in enumerate(raw_entries):
        if not isinstance(raw, dict):
            raise CorpusError(f"Corpus entry {index} is not a mapping")
        try:
            slug = str(raw["slug"])
            scheme_id = str(raw["scheme_id"])
            page_type = str(raw["page_type"])
            url = str(raw["url"])
        except KeyError as exc:
            raise CorpusError(f"Corpus entry {index} missing field: {exc}") from exc

        expected_facts = raw.get("expected_facts", [])
        selectors = raw.get("selectors", {})
        if not isinstance(expected_facts, list) or not all(
            isinstance(item, str) for item in expected_facts
        ):
            raise CorpusError(f"Entry {slug}: expected_facts must be a list of strings")
        if not isinstance(selectors, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in selectors.items()
        ):
            raise CorpusError(f"Entry {slug}: selectors must be a string map")
        if page_type not in {"amc", "scheme"}:
            raise CorpusError(f"Entry {slug}: invalid page_type {page_type!r}")
        if not slug or not scheme_id:
            raise CorpusError(f"Entry {index}: slug and scheme_id are required")

        parsed = urlparse(url)
        if parsed.scheme != "https":
            raise CorpusError(f"Entry {slug}: URL must use https")
        if parsed.hostname != expected_host:
            raise CorpusError(f"Entry {slug}: URL host is outside the locked corpus")
        if parsed.path not in ALLOWED_PATHS:
            raise CorpusError(f"Entry {slug}: URL path is outside the locked corpus")
        if url not in registry_urls:
            raise CorpusError(f"Entry {slug}: URL does not match data/schemes.json")

        for label, value, seen in (
            ("slug", slug, slugs),
            ("scheme_id", scheme_id, scheme_ids),
            ("url", url, urls),
        ):
            if value in seen:
                raise CorpusError(f"Duplicate {label} in corpus manifest: {value}")
            seen.add(value)

        if page_type == "scheme" and frozenset(expected_facts) != SCHEME_FACTS:
            raise CorpusError(f"Entry {slug}: scheme pages must list all 9 fact fields")
        if page_type == "amc" and expected_facts:
            raise CorpusError(f"Entry {slug}: AMC page must not list scheme facts")
        if registry_by_id.get(scheme_id) != url:
            raise CorpusError(
                f"Entry {slug}: scheme_id/url pair disagrees with registry"
            )

        entries.append(
            CorpusEntry(
                slug=slug,
                scheme_id=scheme_id,
                url=url,
                page_type=page_type,  # type: ignore[arg-type]
                expected_facts=tuple(expected_facts),
                selectors=selectors,
            )
        )

    if scheme_ids != frozenset(registry_by_id):
        raise CorpusError("corpus scheme_ids do not match data/schemes.json")
    return tuple(entries)


SOURCE_URLS: frozenset[str] = frozenset(entry.url for entry in load_corpus())
