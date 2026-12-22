from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.errors import CorpusError
from src.ingest.corpus import DEFAULT_CORPUS, SOURCE_URLS, load_corpus
from src.registry import load_registry


def _registry_urls() -> frozenset[str]:
    payload = json.loads(Path("data/schemes.json").read_text(encoding="utf-8"))
    return frozenset(str(record["url"]) for record in payload["schemes"])


def test_manifest_has_exactly_five_locked_entries() -> None:
    entries = load_corpus()
    assert len(entries) == 5
    assert frozenset(entry.url for entry in entries) == SOURCE_URLS
    assert SOURCE_URLS == _registry_urls()
    assert len({entry.slug for entry in entries}) == 5
    assert len({entry.scheme_id for entry in entries}) == 5


def test_scheme_pages_declare_all_nine_facts_and_amc_declares_none() -> None:
    for entry in load_corpus():
        if entry.page_type == "scheme":
            assert len(entry.expected_facts) == 9
        else:
            assert entry.expected_facts == ()


def test_no_alias_maps_to_two_schemes() -> None:
    registry = load_registry()
    owners: dict[str, str] = {}
    for scheme in registry.schemes:
        for alias in scheme.aliases:
            assert alias not in owners or owners[alias] == scheme.scheme_id
            owners[alias] = scheme.scheme_id
    assert len(owners) > 0


def test_every_scheme_url_is_in_source_urls() -> None:
    registry = load_registry()
    assert frozenset(registry.all_urls()) == SOURCE_URLS
    assert (
        registry.lookup_alias("exit load of flexi cap")
        == registry.by_id["hdfc-flexi-cap"]
    )
    assert registry.lookup_alias("ELSS tax saver") == registry.by_id["hdfc-elss"]
    assert registry.lookup_alias("hdfc mutual fund") == registry.by_id["amc-hdfc"]


def test_sixth_url_in_temp_manifest_is_rejected(tmp_path: Path) -> None:
    original = Path(DEFAULT_CORPUS).read_text(encoding="utf-8")
    extra = (
        "\n  - slug: hdfc-extra\n"
        "    scheme_id: hdfc-extra\n"
        "    page_type: scheme\n"
        "    url: https://example.com/mutual-funds/hdfc-extra-fund\n"
        "    expected_facts: []\n"
        "    selectors: {}\n"
    )
    temp_manifest = tmp_path / "corpus.yaml"
    temp_manifest.write_text(original + extra, encoding="utf-8")

    load_corpus.cache_clear()
    with pytest.raises(CorpusError):
        load_corpus(temp_manifest)
    load_corpus.cache_clear()


def test_scheme_and_source_routes_return_five_entries() -> None:
    with TestClient(app) as client:
        schemes_response = client.get("/api/schemes")
        sources_response = client.get("/api/sources")

    assert schemes_response.status_code == 200
    assert sources_response.status_code == 200
    schemes = schemes_response.json()["schemes"]
    sources = sources_response.json()["sources"]
    assert len(schemes) == 5
    assert len(sources) == 5
    assert frozenset(item["url"] for item in sources) == SOURCE_URLS
    assert all(set(item) == {"url", "title", "scheme_id"} for item in sources)
