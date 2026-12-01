import asyncio
import json
from types import SimpleNamespace

import httpx2

from paper_rag.evaluation.evaluation_pipeline import EvaluationRecord, ResourceMetrics
from paper_rag.evaluation.evidence_metrics import EvidenceEvaluation, EvidenceScores
from paper_rag.evaluation.qasper_metrics import AnswerabilityScores, AnswerScores
from paper_rag.evaluation.ragas_evaluator import (
    MetricScore,
    RagasEvaluator,
    RagasSample,
    RagasScores,
)
from paper_rag.evaluation.token_usage import TokenUsage, TokenUsageTracker


class TrackingMetric:
    def __init__(
        self,
        tracker: TokenUsageTracker,
        *,
        value: float,
        call_count: int,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        self.tracker = tracker
        self.value = value
        self.call_count = call_count
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    async def ascore(self, **_kwargs):
        for _ in range(self.call_count):
            request = httpx2.Request(
                "POST",
                "https://open.bigmodel.cn/api/paas/v4/chat/completions",
            )
            await self.tracker.on_request(request)

            response = httpx2.Response(
                200,
                request=request,
                json={
                    "usage": {
                        "prompt_tokens": self.input_tokens,
                        "completion_tokens": self.output_tokens,
                        "total_tokens": self.input_tokens + self.output_tokens,
                    }
                },
            )
            await self.tracker.on_response(response)

        return SimpleNamespace(value=self.value)


def test_httpx_hooks_capture_chat_completion_usage():
    tracker = TokenUsageTracker()

    async def run():
        async def handler(request):
            return httpx2.Response(
                200,
                request=request,
                json={
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 4,
                        "total_tokens": 16,
                    }
                },
            )

        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler),
            event_hooks={
                "request": [tracker.on_request],
                "response": [tracker.on_response],
            },
        ) as client:
            with tracker.evaluation_scope() as session:
                with tracker.metric_scope("faithfulness"):
                    response = await client.post(
                        "https://open.bigmodel.cn/api/paas/v4/chat/completions",
                        json={"model": "glm-4.7"},
                    )

                assert response.status_code == 200
                return session.snapshot("faithfulness")

    usage = asyncio.run(run())

    assert usage.api_call_count == 1
    assert usage.response_count == 1
    assert usage.failed_call_count == 0
    assert usage.input_tokens == 12
    assert usage.output_tokens == 4
    assert usage.total_tokens == 16
    assert usage.usage_complete is True


def test_non_chat_completion_requests_are_ignored():
    tracker = TokenUsageTracker()

    async def run():
        request = httpx2.Request(
            "POST",
            "https://api.example.com/v4/embeddings",
        )
        response = httpx2.Response(
            200,
            request=request,
            json={"usage": {"prompt_tokens": 10, "total_tokens": 10}},
        )

        with tracker.evaluation_scope() as session:
            with tracker.metric_scope("faithfulness"):
                await tracker.on_request(request)
                await tracker.on_response(response)

            return session.snapshot("faithfulness")

    usage = asyncio.run(run())

    assert usage.api_call_count == 0
    assert usage.response_count == 0
    assert usage.input_tokens == 0
    assert usage.total_tokens == 0
    assert usage.usage_complete is True


def test_missing_usage_is_reported_as_incomplete():
    tracker = TokenUsageTracker()

    async def run():
        request = httpx2.Request(
            "POST",
            "https://api.example.com/v4/chat/completions",
        )
        response = httpx2.Response(
            429,
            request=request,
            json={"error": {"message": "rate limit"}},
        )

        with tracker.evaluation_scope() as session:
            with tracker.metric_scope("faithfulness"):
                await tracker.on_request(request)
                await tracker.on_response(response)

            return session.snapshot("faithfulness")

    usage = asyncio.run(run())

    assert usage.api_call_count == 1
    assert usage.response_count == 1
    assert usage.failed_call_count == 1
    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.total_tokens is None
    assert usage.usage_complete is False


def test_unanswered_request_is_not_counted_as_zero_usage():
    tracker = TokenUsageTracker()

    async def run():
        request = httpx2.Request(
            "POST",
            "https://api.example.com/v4/chat/completions",
        )

        with tracker.evaluation_scope() as session:
            with tracker.metric_scope("faithfulness"):
                await tracker.on_request(request)

            return session.snapshot("faithfulness")

    usage = asyncio.run(run())

    assert usage.api_call_count == 1
    assert usage.response_count == 0
    assert usage.unanswered_call_count == 1
    assert usage.total_tokens is None
    assert usage.usage_complete is False


def test_token_usage_combine_preserves_unknown_usage():
    combined = TokenUsage.combine(
        [
            TokenUsage(),
            TokenUsage(
                api_call_count=1,
                response_count=1,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                usage_complete=False,
            ),
        ]
    )

    assert combined.api_call_count == 1
    assert combined.input_tokens is None
    assert combined.output_tokens is None
    assert combined.total_tokens is None
    assert combined.usage_complete is False


def test_ragas_evaluator_tracks_usage_per_metric_and_total():
    tracker = TokenUsageTracker()

    evaluator = RagasEvaluator(
        faithfulness=TrackingMetric(
            tracker,
            value=1.0,
            call_count=2,
            input_tokens=10,
            output_tokens=5,
        ),
        answer_relevancy=TrackingMetric(
            tracker,
            value=0.9,
            call_count=1,
            input_tokens=20,
            output_tokens=4,
        ),
        context_precision=TrackingMetric(
            tracker,
            value=0.8,
            call_count=1,
            input_tokens=30,
            output_tokens=6,
        ),
        context_recall=TrackingMetric(
            tracker,
            value=1.0,
            call_count=1,
            input_tokens=40,
            output_tokens=8,
        ),
        usage_tracker=tracker,
    )

    sample = RagasSample(
        user_input="Which optimizer was used?",
        response="Adam",
        retrieved_contexts=("The model uses Adam.",),
        reference="Adam optimizer",
        answerable=True,
    )

    scores = asyncio.run(evaluator.evaluate(sample))

    assert scores.faithfulness.token_usage.api_call_count == 2
    assert scores.faithfulness.token_usage.input_tokens == 20
    assert scores.faithfulness.token_usage.output_tokens == 10
    assert scores.faithfulness.token_usage.total_tokens == 30

    assert scores.answer_relevancy.token_usage.api_call_count == 1
    assert scores.answer_relevancy.token_usage.total_tokens == 24

    assert scores.context_precision.token_usage.total_tokens == 36
    assert scores.context_recall.token_usage.total_tokens == 48

    assert scores.total_token_usage.api_call_count == 5
    assert scores.total_token_usage.input_tokens == 110
    assert scores.total_token_usage.output_tokens == 28
    assert scores.total_token_usage.total_tokens == 138
    assert scores.total_token_usage.usage_complete is True


def test_evaluation_record_serializes_per_metric_and_total_usage():
    metric_usages = (
        TokenUsage(
            api_call_count=2,
            response_count=2,
            usage_report_count=2,
            input_tokens=20,
            output_tokens=10,
            total_tokens=30,
            usage_complete=True,
        ),
        TokenUsage(
            api_call_count=1,
            response_count=1,
            usage_report_count=1,
            input_tokens=20,
            output_tokens=4,
            total_tokens=24,
            usage_complete=True,
        ),
        TokenUsage(
            api_call_count=1,
            response_count=1,
            usage_report_count=1,
            input_tokens=30,
            output_tokens=6,
            total_tokens=36,
            usage_complete=True,
        ),
        TokenUsage(
            api_call_count=1,
            response_count=1,
            usage_report_count=1,
            input_tokens=40,
            output_tokens=8,
            total_tokens=48,
            usage_complete=True,
        ),
    )

    ragas_scores = RagasScores(
        faithfulness=MetricScore(1.0, "ok", 0.1, token_usage=metric_usages[0]),
        answer_relevancy=MetricScore(0.9, "ok", 0.2, token_usage=metric_usages[1]),
        context_precision=MetricScore(0.8, "ok", 0.3, token_usage=metric_usages[2]),
        context_recall=MetricScore(1.0, "ok", 0.4, token_usage=metric_usages[3]),
        total_seconds=1.0,
        total_token_usage=TokenUsage.combine(metric_usages),
    )

    evidence_score = EvidenceScores(1.0, 1.0, 1.0, 1, 1, 1, 0)

    record = EvaluationRecord(
        paper_id="paper-1",
        question_id="question-1",
        split="validation",
        question="Which optimizer was used?",
        retrieval_mode="hybrid",
        generation_model="openai/gpt-oss-120b",
        evaluation_model="glm-4.7",
        evaluation_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        prediction="Adam",
        predicted_answerable=True,
        citation_ids=("E1",),
        cited_chunk_ids=("chunk-1",),
        reference_answers=("Adam",),
        reference_answer_types=("extractive",),
        gold_answerable=True,
        ragas_reference="Adam",
        answer_scores=AnswerScores(1.0, 1.0, 0, "extractive"),
        evidence_scores=EvidenceEvaluation((), evidence_score, None, 0, 0),
        answerability_scores=AnswerabilityScores(
            total_count=1,
            evaluated_count=1,
            excluded_count=0,
            true_positives=0,
            false_positives=0,
            true_negatives=1,
            false_negatives=0,
            accuracy=1.0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
        ),
        ragas_scores=ragas_scores,
        resource_metrics=ResourceMetrics(
            retrieval_candidate_count=1,
            selected_context_count=1,
            citation_count=1,
            context_tokens=10,
            context_budget=2048,
            estimated_prompt_tokens=100,
            estimated_total_tokens=1000,
            actual_prompt_tokens=90,
            actual_completion_tokens=10,
            actual_total_tokens=100,
            prompt_estimate_minus_actual=10,
            actual_budget_exceeded=False,
            retrieval_seconds=0.1,
            preparation_seconds=0.01,
            generation_seconds=0.2,
            ragas_evaluation_seconds=1.0,
            evaluation_pipeline_seconds=1.2,
            rag_pipeline_seconds=0.3,
            end_to_end_seconds=1.5,
        ),
    )

    payload = json.loads(record.to_json())

    assert payload["ragas_metrics"]["faithfulness"]["token_usage"]["total_tokens"] == 30
    assert payload["ragas_metrics"]["total_token_usage"]["api_call_count"] == 5
    assert payload["ragas_metrics"]["total_token_usage"]["input_tokens"] == 110
    assert payload["ragas_metrics"]["total_token_usage"]["output_tokens"] == 28
    assert payload["ragas_metrics"]["total_token_usage"]["total_tokens"] == 138
