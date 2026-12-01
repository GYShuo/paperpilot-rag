from typing import Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EvaluationConfig(BaseSettings):
    """Configuration for the RAGAS evaluator."""

    model_config = SettingsConfigDict(
        env_prefix="EVAL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: SecretStr

    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-3.6-flash"

    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )

    llm_timeout: float = Field(
        default=60.0,
        gt=0.0,
    )

    llm_max_retries: int = Field(
        default=1,
        ge=0,
    )

    llm_max_tokens: int = Field(
        default=4096,
        gt=0,
    )

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    embedding_device: str = "cpu"

    answer_relevancy_strictness: int = Field(
        default=3,
        gt=0,
    )

    @model_validator(mode="after")
    def validate_evaluation_config(self) -> Self:
        if not self.llm_api_key.get_secret_value().strip():
            raise ValueError("Evaluation API key must not be empty.")

        parsed_url = urlsplit(self.llm_base_url.strip())

        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("Evaluation API base URL must be an absolute HTTP(S) URL.")

        if not self.llm_model.strip():
            raise ValueError("Evaluation model must not be empty.")

        if not self.embedding_model.strip():
            raise ValueError("Embedding model must not be empty.")

        return self
