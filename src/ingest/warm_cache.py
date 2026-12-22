from __future__ import annotations

import os
import sys
from pathlib import Path

from src.config import get_settings
from src.errors import CorpusError
from src.ingest.embed import get_model


def warm_cache(hf_home: str | Path) -> int:
    """Download the pinned MiniLM weights into HF_HOME before container start."""
    os.environ.setdefault("HF_HOME", str(hf_home))
    settings = get_settings()
    model = get_model(settings)
    dimension = int(model.get_embedding_dimension())
    return dimension


def main(argv: list[str] | None = None) -> int:
    del argv  # no flags in v1
    settings = get_settings()
    try:
        dimension = warm_cache(settings.hf_home)
    except CorpusError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"model={settings.embed_model}")
    print(f"hf_home={settings.hf_home}")
    print(f"dimension={dimension}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
