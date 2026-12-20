"""Global application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class OllamaSettings(BaseModel):
    """Ollama server configuration (shared by LLM and Embedding)."""

    base_url: str = "http://localhost:11434"
    timeout: int = 180


class LLMSettings(BaseModel):
    """LLM model configuration (Ollama)."""

    model: str = "qwen2.5-coder:3b"
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 8192       # Total context window (input + output) tuned for 4 GB VRAM
    max_tokens: int = 2048    # Max generated output tokens (Ollama `num_predict`)


class EmbeddingSettings(BaseModel):
    """Embedding model configuration (Ollama)."""

    model: str = "qwen3-embedding:0.6b"
    batch_size: int = 8
    dimensions: int = 1024    # Embedding vector dimensionality


class IndexSettings(BaseModel):
    """Indexing storage and chunking configuration."""

    chroma_path: str = "./data/chroma"
    sqlite_path: str = "./data/metadata.db"
    chunk_max_lines: int = 200
    chunk_overlap_lines: int = 20


class RetrievalSettings(BaseModel):
    """Controlled retrieval and context-budget configuration."""

    top_k: int = 10
    max_hops: int = 1
    max_graph_nodes: int = 30
    context_token_budget: int = 4500


class Settings(BaseSettings):
    """Root application settings — loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    index: IndexSettings = Field(default_factory=IndexSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)

    data_dir: Path = Path("./data")
    repos_dir: Path = Path("./repos")
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _warn_if_context_exceeds_num_ctx(self) -> Settings:
        """Warn if evidence budget + max output tokens leaves no headroom in `llm.num_ctx`."""
        prompt_overhead = 512
        required = (
            self.retrieval.context_token_budget
            + self.llm.max_tokens
            + prompt_overhead
        )
        if required > self.llm.num_ctx:
            logger.warning(
                f"Configured token budgets exceed LLM num_ctx: "
                f"context_token_budget({self.retrieval.context_token_budget}) + "
                f"max_tokens({self.llm.max_tokens}) + overhead({prompt_overhead}) = "
                f"{required} > num_ctx({self.llm.num_ctx}). "
                "Ollama may silently truncate input prompts."
            )
        return self


# Singleton
_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the global settings instance (lazy init)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def configure_logging(level: str | None = None) -> None:
    """Configure loguru sink level from `Settings.log_level` (or explicit override)."""
    effective_level = (level or get_settings().log_level).upper()
    logger.remove()
    logger.add(sys.stderr, level=effective_level)
