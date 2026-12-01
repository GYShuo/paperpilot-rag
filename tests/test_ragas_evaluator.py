import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from openai import RateLimitError

from paper_rag.evaluation.ragas_evaluator import (
    RagasEvaluator,
    RagasSample,
    score_metric,
)


def make_metric(value: float):
    metric = Mock()

    metric.ascore = AsyncMock(return_value=SimpleNamespace(value=value))

    return metric


@pytest.fixture
def evaluator():
    return RagasEvaluator(
        faithfulness=make_metric(1.0),
        answer_relevancy=make_metric(0.8),
        context_precision=make_metric(0.9),
        context_recall=make_metric(1.0),
    )


def make_sample(
    *,
    answerable: bool = True,
    contexts: tuple[str, ...] = (
        "The model uses Adam.",
        "The model was evaluated on three datasets.",
    ),
    reference: str | None = "Adam",
):
    return RagasSample(
        user_input="Which optimizer was used?",
        response="Adam" if answerable else "unanswerable",
        retrieved_contexts=contexts,
        reference=reference,
        answerable=answerable,
    )


def test_evaluate_all_metrics(evaluator):
    sample = make_sample()

    result = asyncio.run(evaluator.evaluate(sample))

    assert result.faithfulness.value == 1.0
    assert result.answer_relevancy.value == 0.8
    assert result.context_precision.value == 0.9
    assert result.context_recall.value == 1.0

    assert all(score.status == "ok" for score in result.as_dict().values())

    assert result.total_seconds >= 0


def test_passes_correct_metric_inputs(evaluator):
    sample = make_sample()

    asyncio.run(evaluator.evaluate(sample))

    evaluator.faithfulness.ascore.assert_awaited_once_with(
        user_input=sample.user_input,
        response=sample.response,
        retrieved_contexts=list(sample.retrieved_contexts),
    )

    evaluator.answer_relevancy.ascore.assert_awaited_once_with(
        user_input=sample.user_input,
        response=sample.response,
    )

    evaluator.context_precision.ascore.assert_awaited_once_with(
        user_input=sample.user_input,
        reference=sample.reference,
        retrieved_contexts=list(sample.retrieved_contexts),
    )

    evaluator.context_recall.ascore.assert_awaited_once_with(
        user_input=sample.user_input,
        reference=sample.reference,
        retrieved_contexts=list(sample.retrieved_contexts),
    )


def test_missing_reference(evaluator):
    sample = make_sample(reference=None)

    result = asyncio.run(evaluator.evaluate(sample))

    assert result.faithfulness.status == "ok"
    assert result.answer_relevancy.status == "ok"

    assert result.context_precision.status == "skipped"
    assert result.context_recall.status == "skipped"

    assert result.context_precision.value is None
    assert result.context_recall.value is None

    evaluator.context_precision.ascore.assert_not_awaited()
    evaluator.context_recall.ascore.assert_not_awaited()


def test_model_abstention(evaluator):
    sample = make_sample(answerable=False)

    result = asyncio.run(evaluator.evaluate(sample))

    assert result.faithfulness.status == "skipped"
    assert result.answer_relevancy.status == "skipped"

    assert result.context_precision.status == "ok"
    assert result.context_recall.status == "ok"

    evaluator.faithfulness.ascore.assert_not_awaited()
    evaluator.answer_relevancy.ascore.assert_not_awaited()


def test_empty_context(evaluator):
    sample = make_sample(contexts=())

    result = asyncio.run(evaluator.evaluate(sample))

    assert result.faithfulness.status == "skipped"
    assert result.answer_relevancy.status == "ok"

    assert result.context_precision.value == 0.0
    assert result.context_recall.value == 0.0

    assert result.context_precision.status == "ok"
    assert result.context_recall.status == "ok"

    evaluator.faithfulness.ascore.assert_not_awaited()
    evaluator.context_precision.ascore.assert_not_awaited()
    evaluator.context_recall.ascore.assert_not_awaited()


def test_metric_failure_does_not_break_other_metrics(evaluator):
    evaluator.faithfulness.ascore.side_effect = RuntimeError("Mock evaluation failure.")

    result = asyncio.run(evaluator.evaluate(make_sample()))

    assert result.faithfulness.status == "error"
    assert result.faithfulness.value is None
    assert result.faithfulness.reason == "RuntimeError"

    assert result.answer_relevancy.status == "ok"
    assert result.context_precision.status == "ok"
    assert result.context_recall.status == "ok"


def test_preserves_valid_zero_score():
    metric = make_metric(0.0)

    result = asyncio.run(score_metric(metric))

    assert result.value == 0.0
    assert result.status == "ok"


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        1.5,
        -0.5,
    ],
)
def test_rejects_invalid_metric_values(value):
    metric = make_metric(value)

    result = asyncio.run(score_metric(metric))

    assert result.value is None
    assert result.status == "error"


def test_allows_negative_answer_relevancy(evaluator):
    evaluator.answer_relevancy.ascore.return_value = SimpleNamespace(value=-0.2)

    result = asyncio.run(evaluator.evaluate(make_sample()))

    assert result.answer_relevancy.value == -0.2
    assert result.answer_relevancy.status == "ok"


def test_empty_question_is_rejected():
    with pytest.raises(ValueError, match="Question"):
        RagasSample(
            user_input=" ",
            response="Adam",
            retrieved_contexts=("Evidence",),
            reference="Adam",
            answerable=True,
        )


def test_invalid_abstention_is_rejected():
    with pytest.raises(ValueError, match="unanswerable"):
        RagasSample(
            user_input="Which optimizer?",
            response="Adam",
            retrieved_contexts=(),
            reference=None,
            answerable=False,
        )


def test_blank_context_is_rejected():
    with pytest.raises(ValueError, match="Contexts"):
        make_sample(contexts=(" ",))


def make_rate_limit_error():
    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )

    response = httpx.Response(
        status_code=429,
        request=request,
    )

    return RateLimitError(
        "Mock rate limit.",
        response=response,
        body=None,
    )


def test_rate_limit_stops_remaining_api_metrics(evaluator):
    evaluator.faithfulness.ascore.side_effect = make_rate_limit_error()

    result = asyncio.run(evaluator.evaluate(make_sample()))

    assert result.faithfulness.status == "error"
    assert result.faithfulness.reason == "rate_limit"

    assert result.answer_relevancy.status == "skipped"
    assert result.context_precision.status == "skipped"
    assert result.context_recall.status == "skipped"

    evaluator.answer_relevancy.ascore.assert_not_awaited()
    evaluator.context_precision.ascore.assert_not_awaited()
    evaluator.context_recall.ascore.assert_not_awaited()


def test_wrapped_rate_limit_is_detected():
    original_error = make_rate_limit_error()

    wrapped_error = RuntimeError("Wrapped API error.")
    wrapped_error.__cause__ = original_error

    metric = make_metric(1.0)
    metric.ascore.side_effect = wrapped_error

    result = asyncio.run(score_metric(metric))

    assert result.status == "error"
    assert result.reason == "rate_limit"
    assert result.value is None
