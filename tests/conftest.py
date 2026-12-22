from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

# Tests must never require a real Groq key. Set before any src.api import.
os.environ.setdefault("GROQ_API_KEY", "test-key-for-p0")

from src.config import get_settings


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
