from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseSettings):
    """Configuration for an OpenAI-compatible LLM service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="LLM_",
        extra="ignore",
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )

    api_key: SecretStr
    base_url: AnyHttpUrl
    model: str = Field(min_length=1)
    api_mode: Literal["openai", "mlx"] = "openai"

    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    max_completion_tokens: int = Field(default=1536, gt=0)
    reasoning_effort: Literal["low", "medium", "high"] | None = None

    timeout: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=1, ge=0, le=3)

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def omit_blank_reasoning_effort(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("LLM API key cannot be empty.")

        return value
