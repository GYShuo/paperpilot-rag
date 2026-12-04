import json
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from openai import APIError, APIStatusError, OpenAI
from openai.types.chat import ChatCompletionMessageParam

from paper_rag.generation.config import LLMConfig


class LLMGenerationError(RuntimeError):
    """Raised when an LLM request or response is invalid."""

    def __init__(
        self,
        message: str,
        *,
        upstream_status: int | None = None,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(message)
        self.upstream_status = upstream_status
        self.retry_after = retry_after


@dataclass(frozen=True)
class GenerationResult:
    """A structured LLM generation result."""

    model: str
    raw_text: str
    data: dict[str, Any]

    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None

    latency_seconds: float
    finish_reason: str


class LLMClient:
    """Unified client for OpenAI-compatible LLM services."""

    def __init__(
        self,
        config: LLMConfig,
        client: OpenAI | None = None,
    ) -> None:
        self.config = config

        self._client = (
            client
            if client is not None
            else OpenAI(
                api_key=config.api_key.get_secret_value(),
                base_url=str(config.base_url),
                timeout=config.timeout,
                max_retries=config.max_retries,
            )
        )

    def generate_json(
        self,
        messages: list[ChatCompletionMessageParam],
    ) -> GenerationResult:
        """Generate and parse a JSON object from the supplied messages."""

        if not messages:
            raise ValueError("Messages cannot be empty.")

        extra_parameters = {}

        if self.config.reasoning_effort is not None:
            extra_parameters["reasoning_effort"] = self.config.reasoning_effort

        start_time = perf_counter()

        try:
            response = self._client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                max_completion_tokens=(self.config.max_completion_tokens),
                response_format={"type": "json_object"},
                stream=False,
                **extra_parameters,
            )

        except APIError as exc:
            error_name = type(exc).__name__
            status_code = None
            retry_after = None
            if isinstance(exc, APIStatusError):
                status_code = exc.status_code
                if status_code == 429:
                    retry_after = exc.response.headers.get("Retry-After")

            message = f"LLM API request failed: {error_name}"

            if status_code is not None:
                message += f" (HTTP {status_code})"

            raise LLMGenerationError(
                message, upstream_status=status_code, retry_after=retry_after
            ) from None

        latency = perf_counter() - start_time

        if not response.choices:
            raise LLMGenerationError("LLM returned no choices.")

        choice = response.choices[0]

        if choice.finish_reason != "stop":
            raise LLMGenerationError(
                f"LLM generation ended with finish_reason={choice.finish_reason!r}."
            )

        content = choice.message.content

        if not isinstance(content, str) or not content.strip():
            raise LLMGenerationError("LLM returned empty content.")

        try:
            data = json.loads(content)

        except json.JSONDecodeError as exc:
            raise LLMGenerationError("LLM returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise LLMGenerationError("LLM response must be a JSON object.")

        usage = response.usage

        return GenerationResult(
            model=response.model,
            raw_text=content,
            data=data,
            prompt_tokens=(usage.prompt_tokens if usage is not None else None),
            completion_tokens=(usage.completion_tokens if usage is not None else None),
            total_tokens=(usage.total_tokens if usage is not None else None),
            latency_seconds=latency,
            finish_reason=choice.finish_reason,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""

        self._client.close()
