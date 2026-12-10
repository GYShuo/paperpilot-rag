import os
from typing import Annotated

from pydantic import Field, StringConstraints, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_EMBED_MODEL_ALIASES: dict[str, str] = {
    "all-MiniLM-L6-v2": DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_NAME: DEFAULT_MODEL_NAME,
}


def canonical_embed_model_name(name: str) -> str:
    """Normalize known embedding model aliases while preserving distinct model IDs."""
    stripped = name.strip()
    return _EMBED_MODEL_ALIASES.get(stripped, stripped)


class RetrievalConfig(BaseSettings):
    """Configuration for embedding and reranker models."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        str_strip_whitespace=True,
    )

    embedding_model: str = DEFAULT_MODEL_NAME
    embedding_query_prefix: (
        Annotated[str, StringConstraints(strip_whitespace=False)] | None
    ) = None
    embedding_max_seq_length: int | None = Field(default=None, gt=0)

    reranker_enabled: bool = False
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_top_n: int = Field(default=25, ge=1, le=200)
    reranker_batch_size: int = Field(default=16, ge=1)
    reranker_device: str | None = None
    reranker_allow_fallback: bool = False

    @field_validator("embedding_model", mode="before")
    @classmethod
    def default_blank_embedding_model(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return DEFAULT_MODEL_NAME
        return value

    @field_validator("reranker_model", mode="before")
    @classmethod
    def default_blank_reranker_model(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return "BAAI/bge-reranker-base"
        return value

    @field_validator("embedding_max_seq_length", "reranker_device", mode="before")
    @classmethod
    def omit_blank_optional_values(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


def resolve_embed_model_name(model_name: str | None = None) -> str:
    """Resolve the active embedding model name without loading weights."""
    if isinstance(model_name, str) and model_name.strip():
        return model_name.strip()

    env_model = os.getenv("EMBEDDING_MODEL")
    if env_model is not None and env_model.strip():
        return env_model.strip()

    configured = RetrievalConfig().embedding_model.strip()
    return configured or DEFAULT_MODEL_NAME
