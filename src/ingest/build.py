from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from src.config import Settings, get_settings
from src.errors import CorpusError
from src.ingest.chunk import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_PROCESSED_DIR,
    build_chunks,
    write_chunks_jsonl,
)
from src.ingest.corpus import load_corpus
from src.ingest.embed import embed_many, embedding_dimension
from src.ingest.extract import DEFAULT_SELECTORS, extract_all, write_processed
from src.ingest.index import Indexer
from src.ingest.load import DEFAULT_RAW_DIR, fetch, snapshot

DEFAULT_RAW_DIR_PATH = Path(DEFAULT_RAW_DIR)


@dataclass(frozen=True)
class BuildReport:
    load_pages: int
    extract_pages: int
    facts: int
    chunks: int
    fact_cards: int
    vectors: int
    new_vectors: int
    dimension: int
    collection: str
    index_count: int

    def render(self) -> str:
        return "\n".join(
            (
                f"LOAD       {self.load_pages}/5 pages",
                f"EXTRACT    {self.extract_pages}/5 pages, {self.facts} facts",
                f"CHUNK      {self.chunks} chunks, {self.fact_cards} fact cards",
                (
                    f"EMBED      {self.vectors} vectors ({self.new_vectors} new), "
                    f"dim={self.dimension}"
                ),
                f"INDEX      {self.collection}, count={self.index_count}",
            )
        )


def verify_snapshots(raw_dir: str | Path = DEFAULT_RAW_DIR) -> int:
    """Fail fast if any locked page is missing or its sidecar hash is stale."""
    directory = Path(raw_dir)
    entries = load_corpus()
    for entry in entries:
        html_path = directory / f"{entry.slug}.html"
        meta_path = directory / f"{entry.slug}.meta.json"
        if not html_path.exists() or not meta_path.exists():
            raise CorpusError(f"Missing snapshot for {entry.slug}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual = "sha256:" + hashlib.sha256(html_path.read_bytes()).hexdigest()
        if str(meta.get("content_hash")) != actual:
            raise CorpusError(f"Snapshot hash mismatch for {entry.slug}")
    return len(entries)


def fetch_snapshots(raw_dir: str | Path, settings: Settings) -> int:
    """Refresh the five locked snapshots. No crawl, no link following."""
    directory = Path(raw_dir)
    for entry in load_corpus():
        page = fetch(entry, settings=settings)
        snapshot(page, directory)
    return verify_snapshots(directory)


def run_build(
    *,
    settings: Settings | None = None,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
    chroma_dir: str | Path | None = None,
    collection: str | None = None,
    fetch_first: bool = False,
    selectors_path: str | Path = DEFAULT_SELECTORS,
) -> BuildReport:
    """Run LOAD -> EXTRACT -> CHUNK -> EMBED -> INDEX, all-or-nothing for INDEX."""
    config = settings if settings is not None else get_settings()
    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)
    chunks_file = Path(chunks_path)

    if fetch_first:
        loaded = fetch_snapshots(raw_path, config)
    else:
        loaded = verify_snapshots(raw_path)

    pages = extract_all(
        raw_dir=raw_path,
        selectors_path=selectors_path,
        out_dir=processed_path,
    )
    for page in pages:
        write_processed(page, processed_path)
    facts = sum(value is not None for page in pages for value in page.facts.values())

    chunks = build_chunks(
        processed_dir=processed_path,
        raw_dir=raw_path,
        settings=config,
    )
    write_chunks_jsonl(chunks, chunks_file)
    fact_cards = sum(chunk.chunk_id.endswith("__fact-card__000") for chunk in chunks)

    index_settings = config.model_copy(
        update={
            "chroma_dir": str(chroma_dir)
            if chroma_dir is not None
            else config.chroma_dir,
            "chroma_collection": collection or config.chroma_collection,
        }
    )
    indexer = Indexer(index_settings)
    existing = indexer.existing_hashes()
    changed = [
        chunk for chunk in chunks if existing.get(chunk.chunk_id) != chunk.content_hash
    ]
    dimension = embedding_dimension(settings=config)
    # Model inference completes before any index mutation, so a failure leaves
    # the collection untouched.
    vectors = embed_many(changed, settings=config) if changed else []
    indexer.delete_missing({chunk.chunk_id for chunk in chunks})
    indexer.upsert(changed, vectors)

    stats = indexer.stats()
    if stats.count != len(chunks):
        raise CorpusError(
            f"Index has {stats.count} chunks but chunks.jsonl has {len(chunks)}"
        )
    return BuildReport(
        load_pages=loaded,
        extract_pages=len(pages),
        facts=facts,
        chunks=len(chunks),
        fact_cards=fact_cards,
        vectors=len(chunks),
        new_vectors=len(changed),
        dimension=dimension,
        collection=stats.collection,
        index_count=stats.count,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the versioned Chroma index from the locked corpus."
    )
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS_PATH))
    parser.add_argument("--chroma-dir", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="refresh the five locked snapshots before extraction",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_build(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            chunks_path=args.chunks,
            chroma_dir=args.chroma_dir,
            collection=args.collection,
            fetch_first=args.fetch,
        )
    except CorpusError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(report.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
