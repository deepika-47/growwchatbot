from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from selectolax.parser import HTMLParser, Node

from src.errors import CorpusError
from src.ingest.corpus import load_corpus
from src.ingest.load import DEFAULT_RAW_DIR
from src.rag.types import CorpusEntry, ParsedPage, Section

DEFAULT_SELECTORS = Path("tests/fixtures/selectors.json")
DEFAULT_PROCESSED_DIR = Path("data/processed")


@dataclass(frozen=True)
class SelectorConfig:
    noise_selectors: tuple[str, ...]
    noise_text_patterns: tuple[str, ...]
    content_selectors: tuple[str, ...]
    section_headings: tuple[str, ...]
    fact_patterns: dict[str, str]
    scopes: dict[str, dict[str, str]]
    source_scopes: dict[str, tuple[str, ...]]

    def scope_for(self, slug: str, field: str) -> str:
        return self.scopes.get(slug, {}).get(field, self.scopes["*"][field])


def _as_path(value: str | Path) -> Path:
    return Path(value)


@dataclass(frozen=True)
class RawPage:
    entry: CorpusEntry
    html: str
    source_title: str
    fetched_at: str
    content_hash: str


def load_selectors(path: str | Path = DEFAULT_SELECTORS) -> SelectorConfig:
    try:
        payload = json.loads(_as_path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusError(f"Cannot read selector config: {path}") from exc

    try:
        config = SelectorConfig(
            noise_selectors=tuple(payload["noise_selectors"]),
            noise_text_patterns=tuple(payload["noise_text_patterns"]),
            content_selectors=tuple(payload["content_selectors"]),
            section_headings=tuple(payload["section_headings"]),
            fact_patterns=dict(payload["fact_patterns"]),
            scopes=dict(payload["scopes"]),
            source_scopes={
                key: tuple(value) for key, value in payload["source_scopes"].items()
            },
        )
    except (KeyError, TypeError) as exc:
        raise CorpusError(f"Invalid selector config: {path}") from exc

    expected = frozenset(
        next(entry.expected_facts for entry in load_corpus() if entry.expected_facts)
    )
    if frozenset(config.fact_patterns) != expected:
        raise CorpusError(
            "Selector config must define exactly the 9 expected fact fields"
        )
    return config


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()


def strip_noise(tree: HTMLParser, config: SelectorConfig) -> None:
    """Remove non-content elements in place. Tables and definition lists stay."""
    for selector in config.noise_selectors:
        for node in tree.css(selector):
            node.decompose()
    # Remove only the matching text nodes, never an element ancestor: a
    # wrapper div may also hold real scheme facts.
    for node in tree.css("*"):
        child = node.child
        while child is not None:
            following = child.next
            if child.tag == "-text":
                text = _normalize(child.text())
                if text and any(
                    re.search(pattern, text, re.IGNORECASE)
                    for pattern in config.noise_text_patterns
                ):
                    child.decompose()
            child = following


def _content_root(tree: HTMLParser, config: SelectorConfig) -> Node:
    for selector in config.content_selectors:
        node = tree.css_first(selector)
        if node is not None:
            return node
    body = tree.css_first("body")
    if body is None:
        raise CorpusError("HTML has no body element")
    return body


def split_sections(tree: HTMLParser, config: SelectorConfig) -> tuple[Section, ...]:
    """Walk the cleaned content in document order; h2/h3 start new sections."""
    root = _content_root(tree, config)
    heading_selector = ",".join(config.section_headings)
    headings = {node.tag for node in root.css(heading_selector)}

    sections: list[Section] = []
    heading = "Overview"
    level = 2
    parts: list[str] = []

    def flush() -> None:
        text = _normalize(" ".join(parts))
        if text:
            sections.append(Section(heading=heading, level=level, text=text))
        parts.clear()

    def walk(node: Node) -> None:
        nonlocal heading, level
        child = node.child
        while child is not None:
            tag = child.tag
            if tag in headings:
                flush()
                heading = (
                    _normalize(child.text(separator=" ", strip=True)) or "Untitled"
                )
                level = int(tag[1])
            elif tag == "-text":
                text = _normalize(child.text())
                if text:
                    parts.append(text)
            else:
                walk(child)
            child = child.next

    walk(root)
    flush()
    if not sections:
        raise CorpusError("No sections could be extracted from the page")
    return tuple(sections)


def _scope_text(
    tree: HTMLParser, config: SelectorConfig, scope: str, raw_text: str
) -> str:
    pieces: list[str] = []
    for selector in config.source_scopes[scope]:
        for node in tree.css(selector):
            text = _normalize(node.text(separator=" ", strip=True))
            if text:
                pieces.append(text)
    return _normalize(" ".join(pieces)) if pieces else raw_text


def extract_facts(
    sections: Iterable[Section],
    expected_fields: Iterable[str],
    config: SelectorConfig,
    *,
    slug: str,
    raw_text: str,
    tree: HTMLParser,
) -> dict[str, str | None]:
    """Capture verbatim values via config regexes and substring-verify them.

    No value is normalized, rounded, converted or otherwise altered. A value
    that cannot be located verbatim in the page text is rejected.
    """
    section_text = _normalize(" ".join(section.text for section in sections))
    facts: dict[str, str | None] = {}

    for field in expected_fields:
        pattern = config.fact_patterns[field]
        scope = config.scope_for(slug, field)
        # Search the configured DOM scope first, then the raw page text: noise
        # stripping must never make a real fact disappear.
        scope_text = _scope_text(tree, config, scope, section_text)
        match = re.search(pattern, scope_text)
        if match is None:
            match = re.search(pattern, raw_text)
        if match is None:
            facts[field] = None
            continue
        value = match.group(1)
        # Verbatim check against the actual page text, not cleaned sections.
        facts[field] = value if value in raw_text else None

    # lock_in is a product rule, not a guess: only ELSS declares it.
    if "lock_in" in facts and slug != "hdfc-elss":
        facts["lock_in"] = None
    return facts


def parse_page(
    entry: CorpusEntry,
    raw: RawPage,
    config: SelectorConfig,
) -> ParsedPage:
    tree = HTMLParser(raw.html)
    strip_noise(tree, config)
    sections = split_sections(tree, config)
    raw_text = _normalize(re.sub(r"<[^>]+>", " ", raw.html))
    facts = extract_facts(
        sections,
        entry.expected_facts,
        config,
        slug=entry.slug,
        raw_text=raw_text,
        tree=tree,
    )
    return ParsedPage(
        entry=entry,
        source_title=raw.source_title,
        fetched_at=raw.fetched_at,
        content_hash=raw.content_hash,
        sections=sections,
        facts=facts,
    )


def read_raw_page(entry: CorpusEntry, raw_dir: str | Path = DEFAULT_RAW_DIR) -> RawPage:
    directory = _as_path(raw_dir)
    html_path = directory / f"{entry.slug}.html"
    meta_path = directory / f"{entry.slug}.meta.json"
    try:
        html = html_path.read_text(encoding="utf-8")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusError(
            f"Missing or invalid snapshot for {entry.slug}: {exc}"
        ) from exc

    tree = HTMLParser(html)
    title_node = tree.css_first("title")
    if title_node is None:
        raise CorpusError(f"Snapshot {entry.slug} has no <title>")
    return RawPage(
        entry=entry,
        html=html,
        source_title=_normalize(title_node.text()),
        fetched_at=str(meta["fetched_at"]),
        content_hash=str(meta["content_hash"]),
    )


def validate(page: ParsedPage) -> None:
    if not page.sections:
        raise CorpusError(f"{page.entry.slug}: page has no sections")
    if page.entry.page_type == "amc":
        return
    filled = sum(value is not None for value in page.facts.values())
    if filled < 6:
        raise CorpusError(
            f"{page.entry.slug}: only {filled}/9 facts extracted (minimum 6)"
        )
    if page.entry.slug == "hdfc-elss":
        if page.facts["lock_in"] is None:
            raise CorpusError("hdfc-elss: lock_in is required")
    elif page.facts["lock_in"] is not None:
        raise CorpusError(
            f"{page.entry.slug}: lock_in must be null for non-ELSS schemes"
        )


def parsed_to_dict(page: ParsedPage) -> dict[str, object]:
    return {
        "slug": page.entry.slug,
        "scheme_id": page.entry.scheme_id,
        "page_type": page.entry.page_type,
        "source_url": page.entry.url,
        "source_title": page.source_title,
        "fetched_at": page.fetched_at,
        "content_hash": page.content_hash,
        "sections": [
            {"heading": s.heading, "level": s.level, "text": s.text}
            for s in page.sections
        ],
        "facts": dict(page.facts),
    }


def write_processed(
    page: ParsedPage, out_dir: str | Path = DEFAULT_PROCESSED_DIR
) -> Path:
    directory = _as_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{page.entry.slug}.json"
    path.write_text(
        json.dumps(parsed_to_dict(page), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def extract_all(
    *,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    selectors_path: str | Path = DEFAULT_SELECTORS,
    out_dir: str | Path = DEFAULT_PROCESSED_DIR,
    slugs: tuple[str, ...] | None = None,
) -> tuple[ParsedPage, ...]:
    config = load_selectors(selectors_path)
    selected = frozenset(slugs) if slugs else None
    pages: list[ParsedPage] = []
    for entry in load_corpus():
        if selected is not None and entry.slug not in selected:
            continue
        page = parse_page(entry, read_raw_page(entry, raw_dir), config)
        validate(page)
        pages.append(page)
    return tuple(pages)
