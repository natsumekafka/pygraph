"""Global configuration — Ollama only (local, free)."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class OllamaSettings(BaseSettings):
    """Ollama server configuration (shared by LLM and Embedding)."""

    base_url: str = "http://localhost:11434"
    timeout: int = 180


class LLMSettings(BaseSettings):
    """LLM model configuration (Ollama)."""

    model: str = "qwen2.5-coder:3b"
    temperature: float = 0.0
    seed: int = 42
    max_tokens: int = 4096


class EmbeddingSettings(BaseSettings):
    """Embedding model configuration (Ollama)."""

    model: str = "qwen3-embedding:0.6b"
    batch_size: int = 8
    dimensions: int = 1024         # qwen3-embedding:0.6b output dim


class IndexSettings(BaseSettings):
    """Indexing storage configuration."""

    chroma_path: str = "./data/chroma"
    sqlite_path: str = "./data/metadata.db"
    chunk_max_lines: int = 200
    chunk_overlap_lines: int = 20


class RetrievalSettings(BaseSettings):
    """Retrieval configuration."""

    top_k: int = 10


class Settings(BaseSettings):
    """Root application settings — loaded from .env."""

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
    logs_dir: Path = Path("./logs")
    log_level: str = "INFO"
    debug: bool = False


# Singleton
_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the global settings instance (lazy init)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
