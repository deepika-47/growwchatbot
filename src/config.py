from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.errors import ConfigurationError

DEFAULT_ENV_FILE = Path(".env")


class Settings(BaseSettings):
    """Single source of runtime configuration.

    No module may read os.environ directly; all tunables are declared here.
    """

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Required
    groq_api_key: str = Field(min_length=1, description="Groq API key (GROQ_API_KEY)")

    # LLM
    groq_model: str = "qwen/qwen3.8-27b"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    top_p: float = Field(default=0.1, gt=0.0, le=1.0)
    max_answer_tokens: int = Field(default=220, gt=0)
    llm_timeout_s: float = Field(default=12.0, gt=0.0)
    llm_retries: int = Field(default=1, ge=0)

    # Prompt budgets (tokens)
    system_token_budget: int = Field(default=380, gt=0)
    context_token_budget: int = Field(default=1400, gt=0)
    question_token_budget: int = Field(default=30, gt=0)

    # Embedding
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_batch_size: int = Field(default=32, gt=0)
    hf_home: str = Field(
        default_factory=lambda: str(Path.home() / ".cache" / "huggingface")
    )

    # Vector store / retrieval
    chroma_dir: str = "data/chroma"
    chroma_collection: str = "hdfc_mf_faq_v1"
    # Precomputed chunk vectors for serverless deployments (no local model/Chroma).
    precomputed_chunks_path: str = "data/chunks/chunks_vectors.json"
    use_chroma: bool = False
    top_k: int = Field(default=4, gt=0)
    candidate_pool: int = Field(default=12, gt=0)
    min_score: float = Field(default=0.35, ge=0.0, le=1.0)
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)

    # Ingestion
    fetch_timeout_s: float = Field(default=15.0, gt=0.0)
    fetch_retries: int = Field(default=2, ge=0)
    chunk_min: int = Field(default=80, gt=0)
    chunk_target_min: int = Field(default=350, gt=0)
    chunk_target_max: int = Field(default=500, gt=0)
    chunk_max: int = Field(default=600, gt=0)
    chunk_overlap: float = Field(default=0.15, ge=0.0, lt=1.0)

    # API limits
    max_message_chars: int = Field(default=500, gt=0)
    max_body_bytes: int = Field(default=8192, gt=0)
    rate_limit_per_min: int = Field(default=20, gt=0)
    rate_limit_max_keys: int = Field(default=10000, gt=0)

    # Session and answer cache
    answer_cache_size: int = Field(default=256, gt=0)
    answer_cache_ttl_s: int = Field(default=3600, gt=0)
    session_max: int = Field(default=10000, gt=0)
    session_ttl_min: int = Field(default=30, gt=0)

    # Operations
    allowed_origins: str = "http://localhost:5173"
    log_level: str = Field(default="info", pattern="^(debug|info|warning|error)$")

    @model_validator(mode="after")
    def check_ranges(self) -> Settings:
        if self.top_k > self.candidate_pool:
            raise ValueError("top_k must be less than or equal to candidate_pool")
        if not (
            self.chunk_min
            <= self.chunk_target_min
            <= self.chunk_target_max
            <= self.chunk_max
        ):
            raise ValueError(
                "chunk bounds must satisfy min <= target_min <= target_max <= max"
            )
        return self

    @property
    def allowed_origins_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.allowed_origins.split(",")
            if origin.strip()
        ]


def get_retrieval_settings(
    env_file: str | Path | None = DEFAULT_ENV_FILE,
) -> Settings:
    """Load retrieval config without requiring a Groq API key.

    API startup still uses ``get_settings`` and keeps the strict key check;
    this helper only substitutes an offline placeholder so the retrieval CLI
    can run before P7 or without any credentials.
    """
    try:
        return get_settings(env_file)
    except ConfigurationError as exc:
        if "GROQ_API_KEY" not in str(exc):
            raise
        path = Path(env_file) if env_file is not None else None
        return Settings(  # type: ignore[call-arg]
            groq_api_key="offline-retrieval",
            _env_file=path if path is not None and path.exists() else None,
        )


@lru_cache(maxsize=1)
def get_settings(env_file: str | Path | None = DEFAULT_ENV_FILE) -> Settings:
    """Return the single cached Settings instance.

    Raises ConfigurationError naming GROQ_API_KEY when the required key is absent,
    so startup failures are readable rather than raw pydantic tracebacks.
    """
    path = Path(env_file) if env_file is not None else None
    try:
        # pydantic-settings documents _env_file but its stubs omit the private kwarg.
        return Settings(  # type: ignore[call-arg]
            _env_file=path if path is not None and path.exists() else None
        )
    except ValidationError as exc:
        missing = [
            location
            for error in exc.errors()
            if error["type"] == "missing"
            for location in error["loc"]
        ]
        if "groq_api_key" in missing:
            raise ConfigurationError(
                "GROQ_API_KEY is required. Set it in .env or as an environment variable. "
                "Get a key from https://console.groq.com/keys."
            ) from exc
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc


def __getattr__(name: str) -> Any:
    """Expose a lazy module-level `settings` object (PEP 562)."""
    if name == "settings":
        return get_settings()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
