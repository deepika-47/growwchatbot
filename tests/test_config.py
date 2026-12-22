from __future__ import annotations

import pytest
from pydantic import ValidationError

import src.config as config_module
from src.config import Settings, get_settings
from src.errors import ConfigurationError


def test_defaults_are_loaded_from_settings() -> None:
    config = get_settings(env_file=None)
    assert config.groq_model == "qwen/qwen3.8-27b"
    assert config.embed_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.min_score == 0.35
    assert config.top_k == 4
    assert config.candidate_pool == 12
    assert config.rate_limit_per_min == 20
    assert config.max_message_chars == 500


def test_module_level_settings_is_lazy_and_cached() -> None:
    # The autouse fixture clears the cache before each test, so resolve the
    # module attribute inside the test rather than at import time.
    assert config_module.settings is get_settings()
    assert get_settings() is get_settings()


def test_missing_groq_key_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        get_settings(env_file=None)


def test_invalid_min_score_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(groq_api_key="test-key", _env_file=None, min_score=1.2)


def test_chunk_bounds_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        Settings(
            groq_api_key="test-key",
            _env_file=None,
            chunk_min=100,
            chunk_target_min=50,
        )


def test_top_k_cannot_exceed_candidate_pool() -> None:
    with pytest.raises(ValidationError):
        Settings(groq_api_key="test-key", _env_file=None, top_k=20, candidate_pool=4)


def test_allowed_origins_parses_csv() -> None:
    config = Settings(
        groq_api_key="test-key",
        _env_file=None,
        allowed_origins="http://localhost:5173, https://demo.example.com",
    )
    assert config.allowed_origins_list == [
        "http://localhost:5173",
        "https://demo.example.com",
    ]
