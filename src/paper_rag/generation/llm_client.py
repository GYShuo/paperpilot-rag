import json
from dataclasses import dataclass
from ipaddress import ip_address
from time import perf_counter
from typing import Any, Literal
from urllib.parse import urlsplit

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, OpenAI
from openai.types.chat import ChatCompletionMessageParam

from paper_rag.generation.config import LLMConfig

_OPENAI_CLIENT_TYPE = OpenAI

ModelErrorCode = Literal[
    "model_timeout",
    "model_rate_limited",
    "model_unavailable",
    "model_request_rejected",
    "model_invalid_response",
    "model_response_truncated",
]


class LLMGenerationError(RuntimeError):
    """Raised when an LLM request or response is invalid."""

    def __init__(
        self,
        message: str,
        *,
        code: ModelErrorCode = "model_invalid_response",
        retry_after: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after

    @classmethod
    def from_api_error(cls, exc: APIError) -> "LLMGenerationError":
        message = f"LLM API request failed: {type(exc).__name__}"
        if isinstance(exc, APITimeoutError):
            return cls(message, code="model_timeout")
        if isinstance(exc, APIConnectionError):
            return cls(message, code="model_unavailable")
        if isinstance(exc, APIStatusError):
            status = exc.status_code
            message += f" (HTTP {status})"
            if status == 429:
                return cls(
                    message,
                    code="model_rate_limited",
                    retry_after=exc.response.headers.get("Retry-After"),
                )
            if status in (408, 504):
                return cls(message, code="model_timeout")
            if status >= 500:
                return cls(message, code="model_unavailable")
            if status == 400 and exc.code == "json_validate_failed":
                return cls(message, code="model_invalid_response")
            return cls(message, code="model_request_rejected")
        return cls(message)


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


@dataclass(frozen=True)
class LLMHealthStatus:
    """Zero-token connectivity probe result for an LLM service."""

    ready: bool
    status: Literal["ready", "unavailable"]
    detail: str
    hint: str | None = None


def _is_loopback_host(config: LLMConfig) -> bool:
    host = (urlsplit(str(config.base_url)).hostname or "").strip("[]")
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host.rstrip(".").casefold() == "localhost"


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

        if self.config.api_mode == "mlx":
            generation_parameters = {"max_tokens": self.config.max_completion_tokens}
        else:
            generation_parameters = {
                "max_completion_tokens": self.config.max_completion_tokens,
                "response_format": {"type": "json_object"},
            }
            if self.config.reasoning_effort is not None:
                generation_parameters["reasoning_effort"] = self.config.reasoning_effort

        start_time = perf_counter()

        try:
            response = self._client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                stream=False,
                **generation_parameters,
            )

        except APIError as exc:
            raise LLMGenerationError.from_api_error(exc) from None

        latency = perf_counter() - start_time

        if not response.choices:
            raise LLMGenerationError("LLM returned no choices.")

        choice = response.choices[0]

        if choice.finish_reason != "stop":
            raise LLMGenerationError(
                f"LLM generation ended with finish_reason={choice.finish_reason!r}.",
                code=(
                    "model_response_truncated"
                    if choice.finish_reason == "length"
                    else "model_invalid_response"
                ),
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

    def check_health(self) -> LLMHealthStatus:
        """Probe upstream model service availability without consuming tokens."""

        probe_client = (
            self._client.with_options(
                timeout=min(self.config.timeout, 3.0),
                max_retries=0,
            )
            if isinstance(self._client, _OPENAI_CLIENT_TYPE)
            else self._client
        )

        try:
            probe_client.models.list()
        except (APIConnectionError, APITimeoutError, OSError):
            hint = (
                "请先在本机启动模型服务后重试"
                if _is_loopback_host(self.config)
                else "请检查远程模型服务地址与网络连通性后重试"
            )
            return LLMHealthStatus(
                ready=False,
                status="unavailable",
                detail="模型服务未启动或无法连接",
                hint=hint,
            )
        except APIStatusError as exc:
            if exc.status_code in (401, 403):
                return LLMHealthStatus(
                    ready=False,
                    status="unavailable",
                    detail="模型服务鉴权失败，请检查 API Key",
                    hint="请核对 .env 中的 LLM_API_KEY 是否正确且有访问权限后重试",
                )
            return LLMHealthStatus(
                ready=False,
                status="unavailable",
                detail="模型服务响应异常",
                hint=f"模型服务返回 HTTP {exc.status_code}，请检查模型服务状态与配置后重试",
            )
        except APIError:
            return LLMHealthStatus(
                ready=False,
                status="unavailable",
                detail="模型服务响应异常",
                hint="请检查模型服务状态与配置后重试",
            )

        return LLMHealthStatus(
            ready=True,
            status="ready",
            detail="模型服务已就绪",
            hint=None,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""

        self._client.close()
