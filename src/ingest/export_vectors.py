"""Export precomputed chunk vectors for serverless retrieval."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.config import get_retrieval_settings
from src.ingest.chunk import DEFAULT_CHUNKS_PATH, load_chunks_jsonl
from src.ingest.embed import encode

DEFAULT_VECTORS_PATH = Path("data/chunks/chunks_vectors.json")


def export(
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
    vectors_path: str | Path = DEFAULT_VECTORS_PATH,
) -> int:
    settings = get_retrieval_settings()
    chunks = load_chunks_jsonl(chunks_path)
    vectors = encode([chunk.embed_text for chunk in chunks], settings=settings)
    records: list[dict[str, Any]] = [
        {**asdict(chunk), "embedding": vector}
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    payload = {
        "model": settings.embed_model,
        "dim": len(vectors[0]) if vectors else 0,
        "count": len(records),
        "chunks": records,
    }
    out = Path(vectors_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return len(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_VECTORS_PATH)
    args = parser.parse_args(argv)
    try:
        count = export(args.chunks, args.out)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"exported={count} path={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
