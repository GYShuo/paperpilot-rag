import json
from collections.abc import Callable, Iterator
from contextlib import closing, suppress
from dataclasses import dataclass
from ipaddress import ip_address
from threading import Event
from time import perf_counter
from typing import Any, ClassVar, Literal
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


class LLMStreamCancelled(RuntimeError):
    """Raised when an in-flight streaming LLM generation is cancelled."""


@dataclass
class _JsonContainerFrame:
    kind: Literal["object", "array"]
    expecting_key: bool = False
    expecting_value: bool = False
    current_key: str | None = None


class _IncrementalJsonAnswerExtractor:
    """Incrementally extract answer text from streaming structured JSON responses."""

    _TARGET_KEYS = frozenset({"text", "answer"})
    _SIMPLE_ESCAPES: ClassVar[dict[str, str]] = {
        '"': '"',
        "\\": "\\",
        "/": "/",
        "b": "\b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
    }

    def __init__(self) -> None:
        self._stack: list[_JsonContainerFrame] = []
        self._in_string = False
        self._string_mode: Literal["key", "target", "skip"] = "skip"
        self._escape = False
        self._unicode_buf: str | None = None
        self._high_surrogate: int | None = None
        self._key_chars: list[str] = []
        self._has_emitted_any = False
        self._segment_emitted = False

    def _emit_char(self, ch: str, out: list[str]) -> None:
        if self._has_emitted_any and not self._segment_emitted:
            out.append("\n")
        self._has_emitted_any = True
        self._segment_emitted = True
        out.append(ch)

    def _flush_pending_surrogate(self, out: list[str]) -> None:
        if self._high_surrogate is None:
            return
        if self._string_mode == "key":
            self._key_chars.append(chr(self._high_surrogate))
        elif self._string_mode == "target":
            self._emit_char(chr(self._high_surrogate), out)
        self._high_surrogate = None

    def _append_decoded(self, text: str, out: list[str]) -> None:
        if self._string_mode == "key":
            self._key_chars.append(text)
        elif self._string_mode == "target" and text:
            self._emit_char(text, out)

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        out: list[str] = []
        for ch in chunk:
            if not self._in_string:
                if ch in " \t\r\n":
                    continue
                if ch == "{":
                    self._stack.append(
                        _JsonContainerFrame(kind="object", expecting_key=True)
                    )
                elif ch == "[":
                    self._stack.append(_JsonContainerFrame(kind="array"))
                elif ch in "}]":
                    if self._stack:
                        self._stack.pop()
                elif ch == ":":
                    if self._stack and self._stack[-1].kind == "object":
                        self._stack[-1].expecting_key = False
                        self._stack[-1].expecting_value = True
                elif ch == ",":
                    if self._stack and self._stack[-1].kind == "object":
                        self._stack[-1].expecting_key = True
                        self._stack[-1].expecting_value = False
                        self._stack[-1].current_key = None
                elif ch == '"':
                    self._in_string = True
                    self._escape = False
                    self._unicode_buf = None
                    self._high_surrogate = None
                    frame = self._stack[-1] if self._stack else None
                    if frame and frame.kind == "object" and frame.expecting_key:
                        self._string_mode = "key"
                        self._key_chars.clear()
                    elif (
                        frame
                        and frame.kind == "object"
                        and frame.expecting_value
                        and frame.current_key in self._TARGET_KEYS
                    ):
                        self._string_mode = "target"
                        self._segment_emitted = False
                    else:
                        self._string_mode = "skip"
                continue

            # Inside a JSON string literal
            if self._unicode_buf is not None:
                if ch in "0123456789abcdefABCDEF":
                    self._unicode_buf += ch
                    if len(self._unicode_buf) == 4:
                        code_unit = int(self._unicode_buf, 16)
                        self._unicode_buf = None
                        if 0xD800 <= code_unit <= 0xDBFF:
                            self._flush_pending_surrogate(out)
                            self._high_surrogate = code_unit
                        elif (
                            0xDC00 <= code_unit <= 0xDFFF
                            and self._high_surrogate is not None
                        ):
                            combined = 0x10000 + (
                                ((self._high_surrogate - 0xD800) << 10)
                                | (code_unit - 0xDC00)
                            )
                            self._high_surrogate = None
                            self._append_decoded(chr(combined), out)
                        else:
                            self._flush_pending_surrogate(out)
                            self._append_decoded(chr(code_unit), out)
                    continue
                self._flush_pending_surrogate(out)
                self._unicode_buf = None

            if self._escape:
                self._escape = False
                if ch == "u":
                    self._unicode_buf = ""
                    continue
                self._flush_pending_surrogate(out)
                decoded = self._SIMPLE_ESCAPES.get(ch, ch)
                self._append_decoded(decoded, out)
                continue

            if ch == "\\":
                self._escape = True
                continue

            self._flush_pending_surrogate(out)

            if ch == '"':
                self._in_string = False
                frame = self._stack[-1] if self._stack else None
                if self._string_mode == "key" and frame and frame.kind == "object":
                    frame.current_key = "".join(self._key_chars)
                    frame.expecting_key = False
                elif frame and frame.kind == "object" and frame.expecting_value:
                    frame.expecting_value = False
                self._string_mode = "skip"
                continue

            self._append_decoded(ch, out)

        return "".join(out)


def _extract_complete_answer_preview(data: dict[str, Any]) -> str:
    claims = data.get("claims")
    if isinstance(claims, list):
        parts = [
            item.get("text").strip()
            for item in claims
            if isinstance(item, dict)
            and isinstance(item.get("text"), str)
            and item.get("text").strip()
        ]
        if parts:
            return "\n".join(parts)
    answer = data.get("answer")
    if isinstance(answer, str):
        return answer.strip()
    return ""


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

    def _parse_json_payload(
        self,
        *,
        model_name: str,
        content: str | None,
        finish_reason: str | None,
        usage: Any,
        latency: float,
    ) -> GenerationResult:
        if finish_reason != "stop":
            raise LLMGenerationError(
                f"LLM generation ended with finish_reason={finish_reason!r}.",
                code=(
                    "model_response_truncated"
                    if finish_reason == "length"
                    else "model_invalid_response"
                ),
            )

        if not isinstance(content, str) or not content.strip():
            raise LLMGenerationError("LLM returned empty content.")

        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMGenerationError("LLM returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise LLMGenerationError("LLM response must be a JSON object.")

        return GenerationResult(
            model=model_name,
            raw_text=content,
            data=data,
            prompt_tokens=(getattr(usage, "prompt_tokens", None) if usage is not None else None),
            completion_tokens=(
                getattr(usage, "completion_tokens", None) if usage is not None else None
            ),
            total_tokens=(getattr(usage, "total_tokens", None) if usage is not None else None),
            latency_seconds=latency,
            finish_reason=finish_reason,
        )

    def generate_json(
        self,
        messages: list[ChatCompletionMessageParam],
        *,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: Event | None = None,
    ) -> GenerationResult:
        """Generate and parse a JSON object from the supplied messages."""

        if not messages:
            raise ValueError("Messages cannot be empty.")

        if cancel_event is not None and cancel_event.is_set():
            raise LLMStreamCancelled("LLM request cancelled before dispatch.")

        if self.config.api_mode == "mlx":
            generation_parameters: dict[str, Any] = {
                "max_tokens": self.config.max_completion_tokens
            }
        else:
            generation_parameters = {
                "max_completion_tokens": self.config.max_completion_tokens,
                "response_format": {"type": "json_object"},
            }
            if self.config.reasoning_effort is not None:
                generation_parameters["reasoning_effort"] = self.config.reasoning_effort

        if on_delta is None:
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

            if cancel_event is not None and cancel_event.is_set():
                raise LLMStreamCancelled("LLM request cancelled.")

            latency = perf_counter() - start_time
            if not response.choices:
                raise LLMGenerationError("LLM returned no choices.")
            choice = response.choices[0]
            return self._parse_json_payload(
                model_name=response.model,
                content=choice.message.content,
                finish_reason=choice.finish_reason,
                usage=response.usage,
                latency=latency,
            )

        stream_parameters = dict(generation_parameters)
        if self.config.api_mode == "openai":
            stream_parameters["stream_options"] = {"include_usage": True}

        start_time = perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                stream=True,
                **stream_parameters,
            )
        except APIError as exc:
            raise LLMGenerationError.from_api_error(exc) from None

        if cancel_event is not None and cancel_event.is_set():
            if hasattr(response, "close") and response is not self._client:
                with suppress(OSError, RuntimeError):
                    response.close()
            raise LLMStreamCancelled("LLM request cancelled.")

        if hasattr(response, "choices"):
            latency = perf_counter() - start_time
            if not response.choices:
                raise LLMGenerationError("LLM returned no choices.")
            choice = response.choices[0]
            result = self._parse_json_payload(
                model_name=response.model,
                content=choice.message.content,
                finish_reason=choice.finish_reason,
                usage=response.usage,
                latency=latency,
            )
            preview = _extract_complete_answer_preview(result.data)
            if preview:
                on_delta(preview)
            return result

        extractor = _IncrementalJsonAnswerExtractor()
        raw_chunks: list[str] = []
        finish_reason: str | None = None
        usage: Any = None
        model_name: str = self.config.model
        saw_choices = False

        def _iter_and_close() -> Iterator[Any]:
            if hasattr(response, "close") and response is not self._client:
                with closing(response):
                    yield from response
            else:
                yield from response

        try:
            for chunk in _iter_and_close():
                if cancel_event is not None and cancel_event.is_set():
                    raise LLMStreamCancelled("LLM stream cancelled by caller.")
                chunk_model = getattr(chunk, "model", None)
                if isinstance(chunk_model, str) and chunk_model.strip():
                    model_name = chunk_model
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage
                choices = getattr(chunk, "choices", None) or ()
                if not choices:
                    continue
                saw_choices = True
                choice = choices[0]
                chunk_finish = getattr(choice, "finish_reason", None)
                if chunk_finish is not None:
                    finish_reason = chunk_finish
                delta = getattr(choice, "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if isinstance(piece, str) and piece:
                    raw_chunks.append(piece)
                    visible = extractor.feed(piece)
                    if visible:
                        on_delta(visible)
        except LLMStreamCancelled:
            raise
        except APIError as exc:
            raise LLMGenerationError.from_api_error(exc) from None

        if cancel_event is not None and cancel_event.is_set():
            raise LLMStreamCancelled("LLM stream cancelled by caller.")

        latency = perf_counter() - start_time
        content = "".join(raw_chunks)
        if not saw_choices and not content.strip():
            raise LLMGenerationError("LLM returned no choices.")
        if finish_reason is None and content.strip():
            finish_reason = "stop"

        return self._parse_json_payload(
            model_name=model_name,
            content=content,
            finish_reason=finish_reason,
            usage=usage,
            latency=latency,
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
