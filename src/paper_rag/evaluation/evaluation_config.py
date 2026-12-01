from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EvaluationConfig(BaseSettings):
    """Configuration for the free-tier RAGAS evaluator."""

    model_config = SettingsConfigDict(
        env_prefix="EVAL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: SecretStr

    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-20b"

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

        if self.llm_base_url.rstrip("/") != "https://api.groq.com/openai/v1":
            raise ValueError("Unexpected evaluation API endpoint.")

        if self.llm_model != "openai/gpt-oss-20b":
            raise ValueError("Unexpected evaluation model.")

        if not self.embedding_model.strip():
            raise ValueError("Embedding model must not be empty.")

        return self
