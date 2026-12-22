from __future__ import annotations

import argparse
import sys

from src.config import get_settings
from src.errors import CorpusError
from src.ingest.browser import fetch_with_browser
from src.ingest.corpus import load_corpus
from src.ingest.load import (
    DEFAULT_RAW_DIR,
    MIN_HTML_CHARS,
    FetchedPage,
    Snapshot,
    fetch,
    snapshot,
    visible_text_length,
)
from src.rag.types import CorpusEntry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Load the 5 locked corpus pages.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--list", action="store_true", help="print configured URLs, no network"
    )
    mode.add_argument(
        "--all", action="store_true", help="fetch and snapshot all 5 pages"
    )
    parser.add_argument(
        "--browser-fallback",
        action="store_true",
        help="use Playwright when a page renders too little text",
    )
    parser.add_argument(
        "--out-dir", default=str(DEFAULT_RAW_DIR), help="snapshot directory"
    )
    return parser


def _load_one(
    entry: CorpusEntry,
    *,
    browser_fallback: bool,
    out_dir: str,
) -> tuple[FetchedPage, Snapshot]:
    settings = get_settings()
    page = fetch(entry, settings=settings)
    if browser_fallback and visible_text_length(page.html) < MIN_HTML_CHARS:
        page = fetch_with_browser(entry, settings=settings)
    return page, snapshot(page, out_dir)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    entries = load_corpus()

    if args.list:
        for entry in entries:
            print(f"{entry.slug}\t{entry.url}")
        return 0

    results: list[tuple[FetchedPage, Snapshot]] = []
    failures: list[str] = []
    for entry in entries:
        try:
            results.append(
                _load_one(
                    entry, browser_fallback=args.browser_fallback, out_dir=args.out_dir
                )
            )
        except CorpusError as exc:
            failures.append(str(exc))

    print(f"{'SLUG':<18} {'STATUS':<8} {'BYTES':>9}  CONTENT_HASH")
    for page, saved in results:
        print(
            f"{page.entry.slug:<18} {page.status:<8} {page.size_bytes:>9}  "
            f"{page.content_hash}  -> {saved.html_path}"
        )

    if failures:
        for failure in failures:
            print(f"ERROR: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
