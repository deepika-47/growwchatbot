from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import get_settings
from src.errors import CorpusError
from src.ingest.embed import embed_one
from src.ingest.index import (
    DEFAULT_SMOKE_PATH,
    SMOKE_TOP_K,
    Indexer,
    SmokeResult,
    promote_collection,
    run_smoke,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect and promote Chroma collections."
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--stats", action="store_true", help="print collection stats")
    action.add_argument(
        "--query", metavar="TEXT", help="raw cosine similarity query (no MMR)"
    )
    action.add_argument("--smoke", action="store_true", help="run the 10-query gate")
    action.add_argument(
        "--promote",
        metavar="NEW_COLLECTION",
        help="smoke-test, flip CHROMA_COLLECTION, then delete the old collection",
    )
    parser.add_argument("--chroma-dir", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--k", type=int, default=3, help="results for --query")
    parser.add_argument(
        "--smoke-top-k",
        type=int,
        default=SMOKE_TOP_K,
        help="candidate pool checked by --smoke and --promote",
    )
    parser.add_argument("--queries", default=str(DEFAULT_SMOKE_PATH))
    parser.add_argument("--env-file", default=str(Path(".env")))
    parser.add_argument(
        "--keep-old",
        action="store_true",
        help="with --promote, keep the old collection after the flip",
    )
    return parser


def _indexer(args: argparse.Namespace) -> Indexer:
    settings = get_settings()
    if args.chroma_dir or args.collection:
        settings = settings.model_copy(
            update={
                "chroma_dir": args.chroma_dir or settings.chroma_dir,
                "chroma_collection": args.collection or settings.chroma_collection,
            }
        )
    return Indexer(settings)


def _smoke(indexer: Indexer, args: argparse.Namespace) -> SmokeResult:
    return run_smoke(
        indexer=indexer,
        embedder=_SmokeEmbedder(),
        queries_path=args.queries,
        collection_name=args.collection,
        top_k=args.smoke_top_k,
    )


class _SmokeEmbedder:
    def embed_one(self, query: str) -> list[float]:
        return embed_one(query)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        indexer = _indexer(args)
        if args.query is not None:
            vector = embed_one(args.query)
            result = indexer.collection(args.collection).query(
                query_embeddings=[vector],
                n_results=args.k,
                include=["metadatas", "distances"],
            )
            print(f"query            {args.query}")
            for rank, (chunk_id, metadata, distance) in enumerate(
                zip(
                    result["ids"][0],
                    result["metadatas"][0],
                    result["distances"][0],
                    strict=True,
                ),
                start=1,
            ):
                print(
                    f"{rank:<2} {1 - float(distance):.4f}  {chunk_id}  "
                    f"[{metadata.get('section', '')}]"
                )
            return 0

        if args.stats:
            stats = indexer.stats(collection_name=args.collection)
            for key, value in stats.to_dict().items():
                print(f"{key:<16} {value}")
            return 0

        if args.smoke:
            result = _smoke(indexer, args)
            print(
                f"smoke            {result.passed}/{result.total} passed "
                f"(top-{args.smoke_top_k})"
            )
            for failure in result.failures:
                print(f"  FAIL {failure}")
            return 0 if result.ok else 1

        if args.promote:
            result = run_smoke(
                indexer=indexer,
                embedder=_SmokeEmbedder(),
                queries_path=args.queries,
                collection_name=args.promote,
                top_k=args.smoke_top_k,
            )
            if not result.ok:
                print(
                    f"ERROR: smoke gate failed ({result.passed}/{result.total})",
                    file=sys.stderr,
                )
                for failure in result.failures:
                    print(f"  FAIL {failure}", file=sys.stderr)
                return 1
            old, new = promote_collection(
                args.promote,
                indexer=indexer,
                env_path=args.env_file,
                delete_old=not args.keep_old,
                smoke=result,
            )
            new_stats = indexer.stats(collection_name=new)
            print(f"promoted         {old} -> {new}")
            print(f"count            {new_stats.count}")
            return 0
    except CorpusError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
