from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import httpx2


@dataclass(frozen=True)
class TokenUsage:
    """Reported token usage and HTTP request statistics for LLM calls."""

    api_call_count: int = 0
    response_count: int = 0
    failed_call_count: int = 0
    unanswered_call_count: int = 0
    usage_report_count: int = 0
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    total_tokens: int | None = 0
    usage_complete: bool = True

    @classmethod
    def combine(cls, usages: Iterable[TokenUsage]) -> TokenUsage:
        items = tuple(usages)
        api_call_count = sum(item.api_call_count for item in items)

        def sum_known(field_name: str) -> int | None:
            values = [
                getattr(item, field_name)
                for item in items
                if item.api_call_count > 0 and getattr(item, field_name) is not None
            ]
            if values:
                return sum(values)
            return 0 if api_call_count == 0 else None

        return cls(
            api_call_count=api_call_count,
            response_count=sum(item.response_count for item in items),
            failed_call_count=sum(item.failed_call_count for item in items),
            unanswered_call_count=sum(item.unanswered_call_count for item in items),
            usage_report_count=sum(item.usage_report_count for item in items),
            input_tokens=sum_known("input_tokens"),
            output_tokens=sum_known("output_tokens"),
            total_tokens=sum_known("total_tokens"),
            usage_complete=all(item.usage_complete for item in items),
        )


@dataclass
class _MutableTokenUsage:
    api_call_count: int = 0
    response_count: int = 0
    failed_call_count: int = 0
    usage_report_count: int = 0

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    input_token_reports: int = 0
    output_token_reports: int = 0
    total_token_reports: int = 0

    def snapshot(self) -> TokenUsage:
        no_calls = self.api_call_count == 0

        return TokenUsage(
            api_call_count=self.api_call_count,
            response_count=self.response_count,
            failed_call_count=self.failed_call_count,
            unanswered_call_count=max(
                self.api_call_count - self.response_count,
                0,
            ),
            usage_report_count=self.usage_report_count,
            input_tokens=(
                self.input_tokens
                if self.input_token_reports
                else (0 if no_calls else None)
            ),
            output_tokens=(
                self.output_tokens
                if self.output_token_reports
                else (0 if no_calls else None)
            ),
            total_tokens=(
                self.total_tokens
                if self.total_token_reports
                else (0 if no_calls else None)
            ),
            usage_complete=(
                no_calls
                or (
                    self.api_call_count == self.response_count
                    and self.api_call_count == self.input_token_reports
                    and self.api_call_count == self.output_token_reports
                    and self.api_call_count == self.total_token_reports
                )
            ),
        )


@dataclass
class TokenUsageSession:
    """Mutable usage collected for one RAGAS sample evaluation."""

    _metrics: dict[str, _MutableTokenUsage] = field(default_factory=dict)

    def _get_metric(self, metric_name: str) -> _MutableTokenUsage:
        return self._metrics.setdefault(metric_name, _MutableTokenUsage())

    def record_request(self, metric_name: str) -> None:
        self._get_metric(metric_name).api_call_count += 1

    def record_response(
        self,
        metric_name: str,
        *,
        status_code: int,
        usage: Any,
    ) -> None:
        metric = self._get_metric(metric_name)
        metric.response_count += 1

        if status_code >= 400:
            metric.failed_call_count += 1

        if not isinstance(usage, dict):
            return

        input_tokens = self._read_count(
            usage.get("prompt_tokens", usage.get("input_tokens"))
        )
        output_tokens = self._read_count(
            usage.get("completion_tokens", usage.get("output_tokens"))
        )
        total_tokens = self._read_count(usage.get("total_tokens"))

        if (
            input_tokens is None
            and total_tokens is not None
            and output_tokens is not None
        ):
            input_tokens = max(total_tokens - output_tokens, 0)

        if (
            output_tokens is None
            and total_tokens is not None
            and input_tokens is not None
        ):
            output_tokens = max(total_tokens - input_tokens, 0)

        if (
            total_tokens is None
            and input_tokens is not None
            and output_tokens is not None
        ):
            total_tokens = input_tokens + output_tokens

        if any(
            value is not None for value in (input_tokens, output_tokens, total_tokens)
        ):
            metric.usage_report_count += 1

        if input_tokens is not None:
            metric.input_tokens += input_tokens
            metric.input_token_reports += 1

        if output_tokens is not None:
            metric.output_tokens += output_tokens
            metric.output_token_reports += 1

        if total_tokens is not None:
            metric.total_tokens += total_tokens
            metric.total_token_reports += 1

    def snapshot(self, metric_name: str) -> TokenUsage:
        metric = self._metrics.get(metric_name)
        return metric.snapshot() if metric is not None else TokenUsage()

    def total_usage(self) -> TokenUsage:
        snapshots = (metric.snapshot() for metric in self._metrics.values())
        return TokenUsage.combine(snapshots)

    @staticmethod
    def _read_count(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        return value


class TokenUsageTracker:
    """Capture OpenAI-compatible chat completion usage through HTTPX2 hooks."""

    def __init__(self) -> None:
        self._session_context: ContextVar[TokenUsageSession | None] = ContextVar(
            "ragas_token_usage_session",
            default=None,
        )
        self._metric_context: ContextVar[str | None] = ContextVar(
            "ragas_token_usage_metric",
            default=None,
        )

    @contextmanager
    def evaluation_scope(self) -> Iterator[TokenUsageSession]:
        session = TokenUsageSession()
        token = self._session_context.set(session)

        try:
            yield session
        finally:
            self._session_context.reset(token)

    @contextmanager
    def metric_scope(self, metric_name: str) -> Iterator[None]:
        token = self._metric_context.set(metric_name)

        try:
            yield
        finally:
            self._metric_context.reset(token)

    @staticmethod
    def _is_chat_completion_path(path: str) -> bool:
        return path.rstrip("/").endswith("/chat/completions")

    async def on_request(self, request: httpx2.Request) -> None:
        if not self._is_chat_completion_path(request.url.path):
            return

        session = self._session_context.get()
        metric_name = self._metric_context.get()

        if session is not None and metric_name is not None:
            session.record_request(metric_name)

    async def on_response(self, response: httpx2.Response) -> None:
        if not self._is_chat_completion_path(response.request.url.path):
            return

        session = self._session_context.get()
        metric_name = self._metric_context.get()

        if session is None or metric_name is None:
            return

        usage: Any = None

        try:
            await response.aread()
            payload = response.json()

            if isinstance(payload, dict):
                usage = payload.get("usage")

        except Exception:  # noqa: BLE001
            usage = None

        session.record_response(
            metric_name,
            status_code=response.status_code,
            usage=usage,
        )
