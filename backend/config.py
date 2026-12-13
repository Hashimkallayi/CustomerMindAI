"""Centralized application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "CustomerMind AI"
    app_env: str = "development"
    debug: bool = False
    api_access_token: SecretStr | None = Field(
        default=None,
        min_length=32,
        max_length=512,
    )

    # LLM providers
    llm_provider: Literal["groq", "ollama"] = "ollama"
    groq_api_key: SecretStr | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    groq_timeout_seconds: int = Field(default=30, ge=1, le=300)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout_seconds: int = Field(default=120, ge=1, le=600)

    # Database
    database_url: str = "sqlite:///./data/customermind.db"

    # Vector database
    qdrant_mode: Literal["local", "server"] = "local"
    qdrant_path: Path = Path("./data/qdrant")
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = Field(default=32, ge=1, le=512)

    # Document processing
    max_upload_size_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    max_document_pages: int = Field(default=2000, ge=1)
    max_docx_uncompressed_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    max_extracted_text_chars: int = Field(default=5_000_000, ge=1)
    chunk_size_chars: int = Field(default=1200, ge=100, le=10000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=9999)

    # Retrieval
    top_k: int = Field(default=5, ge=1, le=50)
    rerank_top_k: int = Field(default=3, ge=1, le=20)
    rrf_constant: int = Field(default=60, ge=1, le=500)
    min_dense_score: float = Field(default=0.30, ge=-1.0, le=1.0)
    max_context_chars: int = Field(default=12000, ge=1000, le=100000)
    qdrant_collection: str = "knowledge_chunks"

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> "Settings":
        """Ensure overlap cannot consume an entire document chunk."""

        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("Chunk overlap must be smaller than chunk size.")
        return self

    @model_validator(mode="after")
    def disable_debug_outside_development(self) -> "Settings":
        """Prevent detailed debug tracebacks in non-development environments."""

        if (
            self.app_env.casefold() not in {"development", "dev", "test", "testing"}
            and self.debug
        ):
            raise ValueError("Debug mode must be disabled outside development.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()
