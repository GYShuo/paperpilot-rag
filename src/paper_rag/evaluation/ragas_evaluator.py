from __future__ import annotations

import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal

from openai import AsyncOpenAI, DefaultAsyncHttpx2Client, RateLimitError

from paper_rag.evaluation.evaluation_config import EvaluationConfig
from paper_rag.evaluation.token_usage import TokenUsage, TokenUsageTracker

if TYPE_CHECKING:
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

MetricStatus = Literal["ok", "skipped", "error"]


@dataclass(frozen=True)
class RagasSample:
    """One sample prepared for RAGAS evaluation."""

    user_input: str
    response: str
    retrieved_contexts: tuple[str, ...]
    reference: str | None
    answerable: bool

    def __post_init__(self) -> None:
        if not self.user_input.strip():
            raise ValueError("Question must not be empty.")

        if not self.response.strip():
            raise ValueError("Response must not be empty.")

        if any(not context.strip() for context in self.retrieved_contexts):
            raise ValueError("Contexts must not be empty strings.")

        if self.reference is not None and not self.reference.strip():
            raise ValueError("Reference must not be blank.")

        if not self.answerable and self.response != "unanswerable":
            raise ValueError("Invalid unanswerable response.")

        if self.answerable and self.response.strip().casefold() == "unanswerable":
            raise ValueError("Inconsistent answerability.")


@dataclass(frozen=True)
class MetricScore:
    """Score, execution status, and API usage of one metric."""

    value: float | None
    status: MetricStatus
    latency_seconds: float
    reason: str | None = None
    token_usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(frozen=True)
class RagasScores:
    """Evaluation results for the four RAGAS metrics."""

    faithfulness: MetricScore
    answer_relevancy: MetricScore
    context_precision: MetricScore
    context_recall: MetricScore

    total_seconds: float
    total_token_usage: TokenUsage = field(default_factory=TokenUsage)

    def as_dict(self) -> dict[str, MetricScore]:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
        }


def skipped_score(reason: str) -> MetricScore:
    return MetricScore(
        value=None,
        status="skipped",
        latency_seconds=0.0,
        reason=reason,
    )


def empty_context_score() -> MetricScore:
    return MetricScore(
        value=0.0,
        status="ok",
        latency_seconds=0.0,
        reason="empty_context_policy",
    )


def is_rate_limit_error(error: Exception) -> bool:
    """Check whether an exception wraps an API rate limit."""

    current: BaseException | None = error
    visited = set()

    while current is not None:
        if id(current) in visited:
            break

        visited.add(id(current))

        if isinstance(current, RateLimitError):
            return True

        current = current.__cause__ or current.__context__

    return False


async def score_metric(
    metric: Any,
    *,
    lower_bound: float = 0.0,
    **kwargs: Any,
) -> MetricScore:
    """Score one metric without converting failures into zero."""

    start = perf_counter()

    try:
        result = await metric.ascore(**kwargs)

        value = float(result.value)

        if not math.isfinite(value):
            raise ValueError("Metric returned a non-finite score.")

        if not lower_bound <= value <= 1.0:
            raise ValueError("Metric score is outside its range.")

        return MetricScore(
            value=value,
            status="ok",
            latency_seconds=perf_counter() - start,
        )

    except Exception as exc:  # noqa: BLE001
        reason = "rate_limit" if is_rate_limit_error(exc) else type(exc).__name__

        return MetricScore(
            value=None,
            status="error",
            latency_seconds=perf_counter() - start,
            reason=reason,
        )


class RagasEvaluator:
    """Evaluate RAG samples using four independent RAGAS metrics."""

    def __init__(
        self,
        faithfulness: Faithfulness,
        answer_relevancy: AnswerRelevancy,
        context_precision: ContextPrecision,
        context_recall: ContextRecall,
        usage_tracker: TokenUsageTracker | None = None,
    ) -> None:
        self.faithfulness = faithfulness
        self.answer_relevancy = answer_relevancy
        self.context_precision = context_precision
        self.context_recall = context_recall
        self.usage_tracker = usage_tracker or TokenUsageTracker()

    async def evaluate(
        self,
        sample: RagasSample,
    ) -> RagasScores:
        """Evaluate applicable metrics and collect their API token usage."""

        with self.usage_tracker.evaluation_scope() as usage_session:
            start = perf_counter()
            contexts = list(sample.retrieved_contexts)
            rate_limited = False

            async def run_metric(
                metric_name: str,
                metric: Any,
                **kwargs: Any,
            ) -> MetricScore:
                nonlocal rate_limited

                if rate_limited:
                    return skipped_score("rate_limit_previous_metric")

                with self.usage_tracker.metric_scope(metric_name):
                    score = await score_metric(metric, **kwargs)

                if score.status == "error" and score.reason == "rate_limit":
                    rate_limited = True

                return replace(
                    score,
                    token_usage=usage_session.snapshot(metric_name),
                )

            # Faithfulness
            if not sample.answerable:
                faithfulness = skipped_score("model_abstained")
            elif not contexts:
                faithfulness = skipped_score("no_retrieved_contexts")
            else:
                faithfulness = await run_metric(
                    "faithfulness",
                    self.faithfulness,
                    user_input=sample.user_input,
                    response=sample.response,
                    retrieved_contexts=contexts,
                )

            # Answer relevancy
            if not sample.answerable:
                answer_relevancy = skipped_score("model_abstained")
            else:
                answer_relevancy = await run_metric(
                    "answer_relevancy",
                    self.answer_relevancy,
                    lower_bound=-1.0,
                    user_input=sample.user_input,
                    response=sample.response,
                )

            # Context precision and context recall
            if sample.reference is None:
                context_precision = skipped_score("no_eligible_reference")
                context_recall = skipped_score("no_eligible_reference")

            elif not contexts:
                context_precision = empty_context_score()
                context_recall = empty_context_score()

            else:
                context_precision = await run_metric(
                    "context_precision",
                    self.context_precision,
                    user_input=sample.user_input,
                    reference=sample.reference,
                    retrieved_contexts=contexts,
                )

                context_recall = await run_metric(
                    "context_recall",
                    self.context_recall,
                    user_input=sample.user_input,
                    reference=sample.reference,
                    retrieved_contexts=contexts,
                )

            return RagasScores(
                faithfulness=faithfulness,
                answer_relevancy=answer_relevancy,
                context_precision=context_precision,
                context_recall=context_recall,
                total_seconds=perf_counter() - start,
                total_token_usage=usage_session.total_usage(),
            )


@asynccontextmanager
async def create_ragas_evaluator(
    config: EvaluationConfig,
) -> AsyncIterator[RagasEvaluator]:
    """Create an evaluator and manage its API client lifecycle."""

    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    usage_tracker = TokenUsageTracker()

    http_client = DefaultAsyncHttpx2Client(
        event_hooks={
            "request": [usage_tracker.on_request],
            "response": [usage_tracker.on_response],
        }
    )

    async with AsyncOpenAI(
        api_key=config.llm_api_key.get_secret_value(),
        base_url=config.llm_base_url,
        timeout=config.llm_timeout,
        max_retries=config.llm_max_retries,
        http_client=http_client,
    ) as client:
        llm = llm_factory(
            model=config.llm_model,
            provider="openai",
            client=client,
            temperature=config.llm_temperature,
            max_tokens=config.llm_max_tokens,
        )

        embeddings = HuggingFaceEmbeddings(
            model=config.embedding_model,
            use_api=False,
            device=config.embedding_device,
            normalize_embeddings=True,
        )

        evaluator = RagasEvaluator(
            faithfulness=Faithfulness(llm=llm),
            answer_relevancy=AnswerRelevancy(
                llm=llm,
                embeddings=embeddings,
                strictness=config.answer_relevancy_strictness,
            ),
            context_precision=ContextPrecision(llm=llm),
            context_recall=ContextRecall(llm=llm),
            usage_tracker=usage_tracker,
        )

        yield evaluator
