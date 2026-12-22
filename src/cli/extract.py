from __future__ import annotations

import argparse
import sys

from src.errors import CorpusError
from src.ingest.corpus import load_corpus
from src.ingest.extract import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_SELECTORS,
    extract_all,
    parsed_to_dict,
    write_processed,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract sections and verbatim facts from raw snapshots."
    )
    parser.add_argument("--slug", help="only extract this corpus slug")
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--selectors", default=str(DEFAULT_SELECTORS))
    parser.add_argument("--out-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--json", action="store_true", help="print full JSON models")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    slugs: tuple[str, ...] | None = (args.slug,) if args.slug else None
    valid_slugs = {entry.slug for entry in load_corpus()}
    if slugs and not set(slugs) <= valid_slugs:
        print(f"ERROR: unknown slug {slugs[0]}", file=sys.stderr)
        return 2

    try:
        pages = extract_all(
            raw_dir=args.raw_dir,
            selectors_path=args.selectors,
            out_dir=args.out_dir,
            slugs=slugs,
        )
    except CorpusError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        import json

        print(
            json.dumps(
                [parsed_to_dict(page) for page in pages], indent=2, ensure_ascii=False
            )
        )
    else:
        print(f"{'SLUG':<18} {'SECTIONS':>8} {'FACTS':>6}  MISSING")
        for page in pages:
            filled = sum(value is not None for value in page.facts.values())
            missing = ",".join(
                key for key, value in page.facts.items() if value is None
            )
            print(
                f"{page.entry.slug:<18} {len(page.sections):>8} {filled:>4}/9  {missing}"
            )

    for page in pages:
        write_processed(page, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
