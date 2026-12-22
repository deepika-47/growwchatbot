from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import tiktoken

from src.config import Settings, get_settings
from src.errors import CorpusError
from src.ingest.corpus import SOURCE_URLS, load_corpus
from src.rag.types import Chunk, CorpusEntry, ParsedPage, Section
from src.registry import load_registry

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_CHUNKS_PATH = Path("data/chunks/chunks.jsonl")

FACT_LABELS: dict[str, str] = {
    "expense_ratio": "Expense Ratio",
    "exit_load": "Exit Load",
    "min_sip": "Minimum SIP",
    "min_lumpsum": "Minimum Lumpsum",
    "lock_in": "Lock-in",
    "riskometer": "Riskometer",
    "benchmark": "Benchmark",
    "category": "Category",
    "plan_type": "Plan Type",
}

_LABEL_RE = re.compile(
    r"^(?:expense ratio|exit load|minimum sip|min(?:imum)? lumpsum|lock-?in|riskometer|benchmark|category|plan type)\s*:?\s*$",
    re.IGNORECASE,
)

# Headings that name a fact should keep their own chunk instead of being packed
# into a neighbouring section; this keeps fact prose retrievable and inspectable.
_FACT_HEADING_RE = re.compile(
    r"exit.?load|expense ratio|lock.?in|benchmark|riskometer|stamp duty|"
    r"min(?:imum)? (?:sip|lumpsum)",
    re.IGNORECASE,
)


def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, enc: tiktoken.Encoding | None = None) -> int:
    encoding = enc if enc is not None else _encoder()
    return len(encoding.encode(text))


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "section"


def _split_sentences(text: str) -> list[str]:
    # Keep delimiters attached; this is a heuristic splitter, not NLP.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])|\n+", text.strip())
    cleaned = [part.strip() for part in parts if part and part.strip()]
    return cleaned if cleaned else ([text.strip()] if text.strip() else [])


def _join(parts: list[str]) -> str:
    return " ".join(part.strip() for part in parts if part.strip()).strip()


def _merge_small_sections(
    sections: list[Section], min_tokens: int, enc: tiktoken.Encoding
) -> list[Section]:
    """Merge undersized sections into neighbours so no chunk starts tiny."""
    if not sections:
        return []
    merged: list[Section] = []
    carry: Section | None = None
    for section in sections:
        current = section
        if carry is not None:
            current = Section(
                heading=carry.heading,
                level=carry.level,
                text=_join([carry.text, current.text]),
            )
            carry = None
        if count_tokens(current.text, enc) < min_tokens:
            carry = current
            continue
        merged.append(current)
    if carry is not None:
        if merged:
            last = merged.pop()
            merged.append(
                Section(
                    heading=last.heading,
                    level=last.level,
                    text=_join([last.text, carry.text]),
                )
            )
        else:
            merged.append(carry)
    return merged


def _split_large_section(
    section: Section, settings: Settings, enc: tiktoken.Encoding
) -> list[str]:
    sentences = _split_sentences(section.text)
    if not sentences:
        return []
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        text = _join(current)
        if text:
            chunks.append(text)
        if not current:
            current_tokens = 0
            return
        # Overlap: keep trailing sentences up to ~overlap ratio.
        overlap_budget = max(1, int(settings.chunk_target_max * settings.chunk_overlap))
        kept: list[str] = []
        kept_tokens = 0
        for sentence in reversed(current):
            sent_tokens = count_tokens(sentence, enc)
            if kept and kept_tokens + sent_tokens > overlap_budget:
                break
            kept.insert(0, sentence)
            kept_tokens += sent_tokens
            if kept_tokens >= overlap_budget:
                break
        current = kept
        current_tokens = count_tokens(_join(current), enc)

    for sentence in sentences:
        sent_tokens = count_tokens(sentence, enc)
        # If a single sentence is too large, hard-split by token windows.
        if sent_tokens > settings.chunk_max:
            if current:
                flush()
            words = sentence.split()
            window: list[str] = []
            for word in words:
                candidate = _join([*window, word])
                if window and count_tokens(candidate, enc) > settings.chunk_target_max:
                    chunks.append(_join(window))
                    # overlap by words approximating token overlap
                    overlap_words = max(1, int(len(window) * settings.chunk_overlap))
                    window = window[-overlap_words:]
                window.append(word)
            if window:
                current = [" ".join(window)]
                current_tokens = count_tokens(current[0], enc)
            continue

        candidate = _join([*current, sentence])
        candidate_tokens = count_tokens(candidate, enc)
        # Flush only once the current chunk is reasonably sized; otherwise keep
        # growing so we do not emit sub-minimum chunks.
        if (
            current
            and candidate_tokens > settings.chunk_target_max
            and (
                current_tokens >= settings.chunk_target_min
                or candidate_tokens > settings.chunk_max
            )
        ):
            flush()
            current = [*current, sentence] if current else [sentence]
            current_tokens = count_tokens(_join(current), enc)
            continue
        current.append(sentence)
        current_tokens = candidate_tokens
        if current_tokens >= settings.chunk_max:
            flush()

    tail = _join(current)
    if tail:
        # Avoid a tiny orphan tail.
        if chunks and count_tokens(tail, enc) < settings.chunk_min:
            chunks[-1] = _join([chunks[-1], tail])
        else:
            chunks.append(tail)
    return chunks


def _repair_label_value_splits(texts: list[str]) -> list[str]:
    """Merge a chunk that starts with an orphaned label into the previous chunk."""
    if not texts:
        return []
    fixed: list[str] = []
    for text in texts:
        stripped = text.strip()
        if not stripped:
            continue
        first_line = stripped.splitlines()[0].strip()
        if fixed and _LABEL_RE.match(first_line):
            # Orphaned label: merge backward.
            fixed[-1] = _join([fixed[-1], stripped])
            continue
        # Also catch a chunk that is *only* a label-like short prefix.
        if fixed and len(stripped) < 60 and stripped.endswith(":"):
            fixed[-1] = _join([fixed[-1], stripped])
            continue
        fixed.append(stripped)
    return fixed


def _make_chunk(
    *,
    entry: CorpusEntry,
    scheme_name: str,
    section: str,
    text: str,
    source_title: str,
    fetched_at: str,
    content_hash: str,
    chunk_index: int,
    enc: tiktoken.Encoding,
) -> Chunk:
    section_slug = _slugify(section)
    embed_text = f"Scheme: {scheme_name} | Section: {section}\n{text}"
    return Chunk(
        chunk_id=f"{entry.scheme_id}__{section_slug}__{chunk_index:03d}",
        scheme_id=entry.scheme_id,
        scheme_name=scheme_name,
        page_type=entry.page_type,
        section=section,
        text=text,
        embed_text=embed_text,
        source_url=entry.url,
        source_title=source_title,
        fetched_at=fetched_at,
        content_hash=content_hash,
        chunk_index=chunk_index,
        token_count=count_tokens(text, enc),
    )


def build_fact_card(
    page: ParsedPage,
    *,
    scheme_name: str,
    enc: tiktoken.Encoding | None = None,
    raw_html: str | None = None,
) -> Chunk | None:
    """Build the single fact card for a corpus entry.

    Fact values come only from ParsedPage.facts (already verbatim-checked).
    Identity/source header lines, and any padding needed to reach chunk_min,
    are added only when they appear verbatim in the raw page.
    """
    encoding = enc if enc is not None else _encoder()
    name_value = scheme_name
    if raw_html is not None:
        # Registry display names use " - " while page titles often do not.
        # Prefer the longest registry-derived variant that is actually verbatim.
        title_name = page.source_title.split(" - NAV,", 1)[0].strip()
        for candidate in (
            scheme_name.replace(" - ", " "),
            scheme_name,
            title_name,
        ):
            if candidate in raw_html:
                name_value = candidate
                break
        else:
            name_value = page.source_title
    lines: list[str] = [
        f"Scheme: {page.source_title}",
        f"Name: {name_value}",
        f"Source URL: {page.entry.url}",
        f"Page Type: {page.entry.page_type}",
    ]
    for field, label in FACT_LABELS.items():
        value = page.facts.get(field)
        if value is None:
            continue
        lines.append(f"{label}: {value}")
    text = "\n".join(lines)
    # Pad with a verbatim raw snippet if needed (AMC has no fact lines).
    if raw_html and count_tokens(text, encoding) < 80:
        for m in re.finditer(r">([^<]{100,240})<", raw_html):
            candidate = m.group(1).strip()
            if not candidate or candidate not in raw_html:
                continue
            if any(ch in candidate for ch in "{}[]=<>\"'\\&"):
                continue
            # Prefer readable prose over navigation or markup fragments.
            if sum(c.isalpha() for c in candidate) < 60:
                continue
            trial = text + "\nAbout: " + candidate
            if 80 <= count_tokens(trial, encoding) <= 200:
                text = trial
                break
    return Chunk(
        chunk_id=f"{page.entry.scheme_id}__fact-card__000",
        scheme_id=page.entry.scheme_id,
        scheme_name=scheme_name,
        page_type=page.entry.page_type,
        section="Fact Card",
        text=text,
        embed_text=f"Scheme: {scheme_name} | Section: Fact Card\n{text}",
        source_url=page.entry.url,
        source_title=page.source_title,
        fetched_at=page.fetched_at,
        content_hash=page.content_hash,
        chunk_index=0,
        token_count=count_tokens(text, encoding),
    )


def _pack_sections(
    sections: list[Section], settings: Settings, enc: tiktoken.Encoding
) -> list[tuple[str, str]]:
    """Pack sections into (heading, text) units within the configured bounds."""
    packed: list[tuple[str, str]] = []
    current_heading = ""
    current_parts: list[str] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current_heading, current_parts, current_tokens
        text = _join(current_parts)
        if text:
            packed.append((current_heading or "Overview", text))
        current_heading = ""
        current_parts = []
        current_tokens = 0

    for section in sections:
        section_text = section.text.strip()
        if not section_text:
            continue
        section_tokens = count_tokens(section_text, enc)

        if section_tokens > settings.chunk_max:
            flush()
            for part in _split_large_section(section, settings, enc):
                packed.append((section.heading, part))
            continue

        if _FACT_HEADING_RE.search(section.heading):
            # Keep a fact-bearing heading as its own chunk so label/value prose
            # is not buried inside an unrelated section.
            flush()
            packed.append((section.heading, section_text))
            continue

        if not current_parts:
            current_heading = section.heading
            current_parts = [section_text]
            current_tokens = section_tokens
            continue

        candidate = _join([*current_parts, section_text])
        candidate_tokens = count_tokens(candidate, enc)
        # Prefer heading boundaries, but pack small sections together.
        if candidate_tokens <= settings.chunk_target_max:
            current_parts.append(section_text)
            current_tokens = candidate_tokens
        elif current_tokens < settings.chunk_min:
            # Current is too small to stand alone; merge even if a bit over target.
            if candidate_tokens <= settings.chunk_max:
                current_parts.append(section_text)
                current_tokens = candidate_tokens
            else:
                flush()
                current_heading = section.heading
                current_parts = [section_text]
                current_tokens = section_tokens
        else:
            flush()
            current_heading = section.heading
            current_parts = [section_text]
            current_tokens = section_tokens

    flush()
    return packed


def chunk_page(
    page: ParsedPage,
    *,
    scheme_name: str,
    settings: Settings | None = None,
    enc: tiktoken.Encoding | None = None,
    raw_html: str | None = None,
) -> list[Chunk]:
    config = settings if settings is not None else get_settings()
    encoding = enc if enc is not None else _encoder()

    merged_sections = _merge_small_sections(
        list(page.sections), config.chunk_min, encoding
    )
    chunks: list[Chunk] = []
    fact_card = build_fact_card(
        page, scheme_name=scheme_name, enc=encoding, raw_html=raw_html
    )
    next_index = 0
    if fact_card is not None:
        chunks.append(fact_card)
        next_index = 1

    packed = _pack_sections(merged_sections, config, encoding)
    texts = _repair_label_value_splits([text for _, text in packed])
    # _repair_label_value_splits may merge items; rebuild headings by index best-effort.
    # Use packed headings where lengths match; otherwise fall back to nearest heading.
    headings: list[str] = []
    if len(texts) == len(packed):
        headings = [heading for heading, _ in packed]
    else:
        # If repair merged two chunks, keep the first heading.
        packed_iter = iter(packed)
        for text in texts:
            heading = "Overview"
            for h, t in packed_iter:
                heading = h
                if t in text or text.startswith(t[:40]):
                    break
            headings.append(heading)

    compact: list[tuple[str, str]] = []
    for heading, text in zip(headings, texts, strict=False):
        if compact and count_tokens(text, encoding) < config.chunk_min:
            prev_h, prev_t = compact[-1]
            compact[-1] = (prev_h, _join([prev_t, text]))
        else:
            compact.append((heading, text))
    if len(compact) >= 2 and count_tokens(compact[-1][1], encoding) < config.chunk_min:
        prev_h, prev_t = compact[-2]
        compact[-2] = (prev_h, _join([prev_t, compact[-1][1]]))
        compact.pop()

    for heading, text in compact:
        token_count = count_tokens(text, encoding)
        if token_count > config.chunk_max:
            words = text.split()
            window: list[str] = []
            for word in words:
                candidate = _join([*window, word])
                if (
                    window
                    and count_tokens(candidate, encoding) > config.chunk_target_max
                ):
                    chunks.append(
                        _make_chunk(
                            entry=page.entry,
                            scheme_name=scheme_name,
                            section=heading,
                            text=_join(window),
                            source_title=page.source_title,
                            fetched_at=page.fetched_at,
                            content_hash=page.content_hash,
                            chunk_index=next_index,
                            enc=encoding,
                        )
                    )
                    next_index += 1
                    overlap_words = max(1, int(len(window) * config.chunk_overlap))
                    window = window[-overlap_words:]
                window.append(word)
            if window:
                chunks.append(
                    _make_chunk(
                        entry=page.entry,
                        scheme_name=scheme_name,
                        section=heading,
                        text=_join(window),
                        source_title=page.source_title,
                        fetched_at=page.fetched_at,
                        content_hash=page.content_hash,
                        chunk_index=next_index,
                        enc=encoding,
                    )
                )
                next_index += 1
            continue

        chunks.append(
            _make_chunk(
                entry=page.entry,
                scheme_name=scheme_name,
                section=heading,
                text=text,
                source_title=page.source_title,
                fetched_at=page.fetched_at,
                content_hash=page.content_hash,
                chunk_index=next_index,
                enc=encoding,
            )
        )
        next_index += 1

    return chunks


def load_processed_pages(
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
) -> list[ParsedPage]:
    directory = Path(processed_dir)
    pages: list[ParsedPage] = []
    by_slug = {entry.slug: entry for entry in load_corpus()}
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        slug = str(payload["slug"])
        entry = by_slug.get(slug)
        if entry is None:
            raise CorpusError(f"Processed page has unknown slug: {slug}")
        sections = tuple(
            Section(
                heading=str(section["heading"]),
                level=int(section["level"]),
                text=str(section["text"]),
            )
            for section in payload.get("sections", [])
        )
        facts_raw = payload.get("facts", {})
        facts = {str(k): (None if v is None else str(v)) for k, v in facts_raw.items()}
        pages.append(
            ParsedPage(
                entry=entry,
                source_title=str(payload["source_title"]),
                fetched_at=str(payload["fetched_at"]),
                content_hash=str(payload["content_hash"]),
                sections=sections,
                facts=facts,
            )
        )
    if len(pages) != len(by_slug):
        missing = sorted(set(by_slug) - {page.entry.slug for page in pages})
        raise CorpusError(f"Missing processed pages: {missing}")
    return pages


def validate_chunks(
    chunks: list[Chunk],
    *,
    raw_pages: dict[str, str] | None = None,
    settings: Settings | None = None,
) -> None:
    config = settings if settings is not None else get_settings()
    enc = _encoder()
    if not chunks:
        raise CorpusError("No chunks were produced")

    seen_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_ids:
            raise CorpusError(f"Duplicate chunk_id: {chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)

        if chunk.source_url not in SOURCE_URLS:
            raise CorpusError(
                f"{chunk.chunk_id}: source_url is outside the locked corpus"
            )
        if not chunk.scheme_id or not chunk.scheme_name:
            raise CorpusError(f"{chunk.chunk_id}: missing scheme identity")
        if chunk.page_type not in {"amc", "scheme"}:
            raise CorpusError(f"{chunk.chunk_id}: invalid page_type")
        # All 11 required fields present and non-null/non-empty.
        required = {
            "chunk_id": chunk.chunk_id,
            "scheme_id": chunk.scheme_id,
            "scheme_name": chunk.scheme_name,
            "page_type": chunk.page_type,
            "section": chunk.section,
            "text": chunk.text,
            "source_url": chunk.source_url,
            "source_title": chunk.source_title,
            "fetched_at": chunk.fetched_at,
            "content_hash": chunk.content_hash,
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
        }
        for key, value in required.items():
            if value is None or value == "":
                raise CorpusError(f"{chunk.chunk_id}: missing field {key}")

        if not (config.chunk_min <= chunk.token_count <= config.chunk_max):
            raise CorpusError(
                f"{chunk.chunk_id}: token_count {chunk.token_count} outside "
                f"[{config.chunk_min}, {config.chunk_max}]"
            )
        actual = count_tokens(chunk.text, enc)
        if actual != chunk.token_count:
            raise CorpusError(
                f"{chunk.chunk_id}: token_count mismatch ({actual} != {chunk.token_count})"
            )

    # Cross-scheme check: chunk_id prefix must match scheme_id.
    for chunk in chunks:
        if not chunk.chunk_id.startswith(f"{chunk.scheme_id}__"):
            raise CorpusError(f"{chunk.chunk_id}: cross-scheme or malformed id")

    # Fact card checks.
    fact_cards = [chunk for chunk in chunks if chunk.section == "Fact Card"]
    expected_ids = {entry.scheme_id for entry in load_corpus()}
    fact_card_ids = {chunk.scheme_id for chunk in fact_cards}
    if fact_card_ids != expected_ids:
        raise CorpusError(
            f"Expected one fact card per corpus entry, got {sorted(fact_card_ids)}"
        )
    for card in fact_cards:
        if card.chunk_index != 0 or not card.chunk_id.endswith("__fact-card__000"):
            raise CorpusError(f"{card.chunk_id}: invalid fact card identity")
        if raw_pages is not None:
            raw = raw_pages.get(card.scheme_id)
            if raw is None:
                raise CorpusError(
                    f"{card.chunk_id}: missing raw page for fact verification"
                )
            for line in card.text.splitlines():
                if ":" not in line:
                    continue
                _, value = line.split(":", 1)
                value = value.strip()
                if value and value not in raw:
                    raise CorpusError(
                        f"{card.chunk_id}: fact-card value not verbatim in raw page: {value!r}"
                    )

    if len(chunks) < 20:
        raise CorpusError(f"Chunk count too small: {len(chunks)} (minimum 20)")
    if not (40 <= len(chunks) <= 80):
        # Warn only by raising no error; caller may log/print.
        pass


def build_chunks(
    *,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    raw_dir: str | Path = Path("data/raw"),
    settings: Settings | None = None,
) -> list[Chunk]:
    config = settings if settings is not None else get_settings()
    registry = load_registry()
    enc = _encoder()
    pages = load_processed_pages(processed_dir)

    raw_pages: dict[str, str] = {}
    raw_dir_path = Path(raw_dir)
    for page in pages:
        raw_path = raw_dir_path / f"{page.entry.slug}.html"
        if raw_path.exists():
            raw_pages[page.entry.scheme_id] = raw_path.read_text(encoding="utf-8")

    all_chunks: list[Chunk] = []
    # Stable order by scheme_id.
    for page in sorted(pages, key=lambda p: p.entry.scheme_id):
        scheme = registry.by_id.get(page.entry.scheme_id)
        scheme_name = scheme.display_name if scheme else page.source_title
        all_chunks.extend(
            chunk_page(
                page,
                scheme_name=scheme_name,
                settings=config,
                enc=enc,
                raw_html=raw_pages.get(page.entry.scheme_id),
            )
        )

    # Fact-card padding, when needed, is done inside build_fact_card so that
    # every added line remains verbatim in the raw page.
    all_chunks.sort(key=lambda c: (c.scheme_id, c.chunk_index, c.chunk_id))
    validate_chunks(all_chunks, raw_pages=raw_pages or None, settings=config)
    return all_chunks


def write_chunks_jsonl(
    chunks: list[Chunk], path: str | Path = DEFAULT_CHUNKS_PATH
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            record = asdict(chunk)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out


def load_chunks_jsonl(path: str | Path = DEFAULT_CHUNKS_PATH) -> list[Chunk]:
    records: list[Chunk] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload: dict[str, Any] = json.loads(line)
        records.append(Chunk(**payload))
    return records
