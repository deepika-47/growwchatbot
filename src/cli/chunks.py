from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.errors import CorpusError
from src.ingest.chunk import (
    DEFAULT_CHUNKS_PATH,
    build_chunks,
    load_chunks_jsonl,
    write_chunks_jsonl,
)
from src.ingest.corpus import load_corpus


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect section-aware chunks and fact cards for one scheme."
    )
    parser.add_argument(
        "--scheme",
        required=True,
        help="scheme_id from the locked corpus (for example hdfc-flexi-cap)",
    )
    parser.add_argument(
        "--chunks",
        default=str(DEFAULT_CHUNKS_PATH),
        help="path to chunks.jsonl",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="rebuild chunks.jsonl before inspecting",
    )
    parser.add_argument(
        "--json", action="store_true", help="print full chunk records as JSON"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    valid_ids = {entry.scheme_id for entry in load_corpus()}
    if args.scheme not in valid_ids:
        print(f"ERROR: unknown scheme {args.scheme}", file=sys.stderr)
        return 2

    path = Path(args.chunks)
    try:
        if args.build or not path.exists():
            write_chunks_jsonl(build_chunks(), path)
        chunks = [
            chunk for chunk in load_chunks_jsonl(path) if chunk.scheme_id == args.scheme
        ]
    except (CorpusError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not chunks:
        print(f"ERROR: no chunks for scheme {args.scheme}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                [chunk.__dict__ for chunk in chunks], indent=2, ensure_ascii=False
            )
        )
        return 0

    fact_cards = [chunk for chunk in chunks if chunk.section == "Fact Card"]
    print(f"SCHEME  {args.scheme}")
    print(f"CHUNKS  {len(chunks)}")
    for card in fact_cards:
        print(f"FACT CARD  {card.chunk_id}  ({card.token_count} tokens)")
        for line in card.text.splitlines():
            print(f"  {line}")
    print()
    print(f"{'CHUNK ID':<44} {'SECTION':<24} {'TOKENS':>6}")
    for chunk in chunks:
        print(f"{chunk.chunk_id:<44} {chunk.section[:24]:<24} {chunk.token_count:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
