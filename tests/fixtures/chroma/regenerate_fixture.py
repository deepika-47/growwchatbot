"""Regenerate the small persistent Chroma index used by retrieval tests.

The fixture deliberately contains 12 chunks: three per scheme (a Fact Card and
two near-duplicate Exit Load chunks). this keeps the index small while still
exercising scheme filters, fact-card promotion and MMR redundancy.
"""

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.config import get_retrieval_settings
from src.ingest.embed import embed_one
from src.ingest.index import Indexer

FIXTURE_DIR = Path(__file__).parent
SCHEME_IDS = (
    "hdfc-elss",
    "hdfc-flexi-cap",
    "hdfc-large-cap",
    "hdfc-mid-cap",
)


def build_fixture() -> None:
    settings = get_retrieval_settings()
    settings.chroma_dir = str(FIXTURE_DIR)
    settings.chroma_collection = "hdfc_mf_faq_p6_fixture"
    indexer = Indexer(settings)
    client = indexer.client
    indexer.delete_collection(settings.chroma_collection)
    collection = client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )

    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []
    embeddings: list[list[float]] = []
    for scheme_id in SCHEME_IDS:
        rows = (
            (
                "Fact Card",
                (
                    f"{scheme_id} facts. Exit load, TER, lock-in period, minimum "
                    "investment, benchmark, category and riskometer."
                ),
            ),
            (
                "Exit Load",
                (
                    f"{scheme_id} exit load is one percent if units are redeemed "
                    "before 365 days."
                ),
            ),
            (
                "Exit Load Details",
                (
                    f"{scheme_id} exit load is one percent for redemptions before "
                    "one year of purchase."
                ),
            ),
        )
        for chunk_index, (section, text) in enumerate(rows):
            documents.append(text)
            metadatas.append(
                {
                    "scheme_id": scheme_id,
                    "section": section,
                    "source_url": f"https://groww.in/mutual-funds/{scheme_id}",
                    "fact_count": 1,
                    "chunk_index": chunk_index,
                }
            )
            ids.append(f"{scheme_id}__{section.lower().replace(' ', '-')}__000")
            embeddings.append(embed_one(text, settings=settings))
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    print(f"wrote {collection.count()} chunks to {FIXTURE_DIR}")


if __name__ == "__main__":
    build_fixture()
