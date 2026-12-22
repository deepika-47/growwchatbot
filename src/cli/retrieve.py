from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

from src.config import Settings, get_retrieval_settings
from src.errors import AppError
from src.rag.resolve import load_scheme_index, resolve_scheme
from src.rag.retrieve import ChromaRetriever
from src.rag.synonyms import normalize_query
from src.rag.types import Resolution, ScoredChunk


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Retrieve grounded chunks without an LLM or API server."
    )
    parser.add_argument("query", help="question to retrieve context for")
    parser.add_argument("--k", type=int, default=None, help="final chunk count")
    parser.add_argument(
        "--scheme", default=None, help="skip resolution and filter by ID"
    )
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--chroma-dir", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--registry", default=None, help="path to schemes.json")
    parser.add_argument(
        "--bench", type=int, metavar="N", help="run N warm retrieves and report p95"
    )
    return parser


def _settings(args: argparse.Namespace) -> Settings:
    settings = get_retrieval_settings()
    updates: dict[str, str] = {}
    if args.chroma_dir:
        updates["chroma_dir"] = args.chroma_dir
    if args.collection:
        updates["chroma_collection"] = args.collection
    return settings.model_copy(update=updates) if updates else settings


def _resolution_line(resolution: Resolution) -> str:
    target = resolution.scheme_id or "-"
    candidates = (
        f" candidates={','.join(resolution.candidates)}"
        if resolution.candidates
        else ""
    )
    return f"{resolution.source} {target} ({resolution.confidence:.3f}){candidates}"


def _result_payload(results: list[ScoredChunk]) -> list[dict[str, object]]:
    return [
        {
            "rank": rank,
            "score": round(item.score, 4),
            "chunk_id": item.chunk.chunk_id,
            "section": item.chunk.section,
            "source_url": item.chunk.source_url,
        }
        for rank, item in enumerate(results, start=1)
    ]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = _settings(args)
        k = settings.top_k if args.k is None else args.k
        if k <= 0 or k > settings.candidate_pool:
            print(
                f"ERROR: --k must be between 1 and {settings.candidate_pool}",
                file=sys.stderr,
            )
            return 2

        schemes_path = (
            Path(args.registry) if args.registry else Path("data/schemes.json")
        )
        resolution = resolve_scheme(args.query, index=load_scheme_index(schemes_path))
        if args.scheme:
            scheme_id = args.scheme
        elif resolution.scheme_id is None and resolution.candidates:
            print(
                "ERROR: ambiguous scheme; use --scheme with one of: "
                + ", ".join(resolution.candidates),
                file=sys.stderr,
            )
            return 2
        else:
            scheme_id = resolution.scheme_id

        retriever = ChromaRetriever(settings)
        started = time.perf_counter()
        results = retriever.retrieve(args.query, scheme_id=scheme_id, k=k)
        latency_ms = (time.perf_counter() - started) * 1000

        p95_ms: float | None = None
        if args.bench:
            if args.bench <= 0:
                print("ERROR: --bench must be positive", file=sys.stderr)
                return 2
            samples: list[float] = []
            retriever.retrieve(args.query, scheme_id=scheme_id, k=k)  # warm
            for _ in range(args.bench):
                tick = time.perf_counter()
                retriever.retrieve(args.query, scheme_id=scheme_id, k=k)
                samples.append((time.perf_counter() - tick) * 1000)
            samples.sort()
            index = max(0, math.ceil(0.95 * len(samples)) - 1)
            p95_ms = samples[index]

        if args.json:
            payload: dict[str, object] = {
                "query": args.query,
                "normalized_query": normalize_query(args.query),
                "resolution": asdict(resolution),
                "scheme_id": scheme_id,
                "latency_ms": round(latency_ms, 2),
                "results": _result_payload(results),
            }
            if p95_ms is not None:
                payload["p95_ms"] = round(p95_ms, 2)
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        print(f"query       {args.query}")
        print(f"normalized  {normalize_query(args.query)}")
        print(f"resolution  {_resolution_line(resolution)}")
        print(f"scheme      {scheme_id or '-'}")
        print(f"latency_ms  {latency_ms:.2f}")
        if p95_ms is not None:
            print(f"p95_ms      {p95_ms:.2f}")
        if not results:
            print("no results")
            return 0
        print("rank  score   chunk_id  section  source_url")
        for item in _result_payload(results):
            print(
                f"{item['rank']:<4}  {item['score']:<6}  "
                f"{item['chunk_id']}  {item['section']}  {item['source_url']}"
            )
        return 0
    except AppError as exc:
        print(f"ERROR: {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
