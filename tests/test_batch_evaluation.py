import asyncio
import json
from types import SimpleNamespace

import pytest

from paper_rag.evaluation.batch_evaluation import (
    BatchEvaluationRunner,
    BatchSample,
)


class FakeRecord:
    def __init__(
        self,
        *,
        status: str = "ok",
        total_tokens: int = 10,
    ) -> None:
        metric = {
            "value": 1.0 if status == "ok" else None,
            "status": status,
            "latency_seconds": 0.1,
            "reason": None if status == "ok" else "rate_limit",
        }

        self.payload = {
            "ragas_metrics": {
                "faithfulness": metric,
                "answer_relevancy": metric,
                "context_precision": metric,
                "context_recall": metric,
                "total_token_usage": {
                    "api_call_count": 1,
                    "response_count": 1,
                    "failed_call_count": 0,
                    "unanswered_call_count": 0,
                    "usage_report_count": 1,
                    "input_tokens": total_tokens - 2,
                    "output_tokens": 2,
                    "total_tokens": total_tokens,
                    "usage_complete": True,
                },
            }
        }

    def to_dict(self):
        return self.payload


def make_sample(question_id: str) -> BatchSample:
    return BatchSample(
        qa=SimpleNamespace(
            paper_id="paper-1",
            question_id=question_id,
        ),
        paper=SimpleNamespace(paper_id="paper-1"),
    )


def make_runner(tmp_path):
    return BatchEvaluationRunner(
        output_path=tmp_path / "results.jsonl",
        failure_path=tmp_path / "failures.jsonl",
        summary_path=tmp_path / "summary.json",
    )


def test_batch_runner_persists_results_and_resumes(tmp_path):
    runner = make_runner(tmp_path)
    samples = [make_sample("q1"), make_sample("q2")]
    calls = []

    async def evaluate(sample):
        calls.append(sample.qa.question_id)
        return FakeRecord(total_tokens=10)

    summary = asyncio.run(
        runner.run(
            samples,
            evaluate,
            split="validation",
            retrieval_mode="hybrid",
        )
    )

    assert calls == ["q1", "q2"]
    assert summary.completed == 2
    assert summary.failed == 0
    assert summary.attempted == 2
    assert summary.total_token_usage.total_tokens == 20
    assert summary.total_token_usage.usage_complete is True

    lines = runner.output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    async def should_not_run(_sample):
        raise AssertionError("Completed samples must not run again.")

    resumed = asyncio.run(
        runner.run(
            samples,
            should_not_run,
            split="validation",
            retrieval_mode="hybrid",
        )
    )

    assert resumed.attempted == 0
    assert resumed.skipped_existing == 2
    assert resumed.completed == 2


def test_partial_samples_are_retried_only_when_requested(tmp_path):
    runner = make_runner(tmp_path)
    samples = [make_sample("q1"), make_sample("q2")]
    calls = []

    async def first_evaluation(sample):
        calls.append(sample.qa.question_id)

        if sample.qa.question_id == "q1":
            return FakeRecord(status="error")

        return FakeRecord()

    first = asyncio.run(
        runner.run(
            samples,
            first_evaluation,
            split="validation",
            retrieval_mode="hybrid",
        )
    )

    assert first.partial == 1
    assert first.completed == 1
    assert first.attempted == 2

    async def retry_evaluation(sample):
        calls.append(sample.qa.question_id)
        return FakeRecord()

    second = asyncio.run(
        runner.run(
            samples,
            retry_evaluation,
            split="validation",
            retrieval_mode="hybrid",
            retry_failed=True,
        )
    )

    assert calls == ["q1", "q2", "q1"]
    assert second.completed == 2
    assert second.partial == 0
    assert second.attempted == 1
    assert second.skipped_existing == 1

    lines = runner.output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3


def test_failed_sample_is_persisted_and_can_be_retried(tmp_path):
    runner = make_runner(tmp_path)
    samples = [make_sample("q1")]

    async def failing_evaluation(_sample):
        raise RuntimeError("Simulated API failure")

    first = asyncio.run(
        runner.run(
            samples,
            failing_evaluation,
            split="validation",
            retrieval_mode="hybrid",
        )
    )

    assert first.failed == 1
    assert first.attempted == 1
    assert first.total_token_usage.usage_complete is False

    failure = json.loads(
        runner.failure_path.read_text(encoding="utf-8").splitlines()[0]
    )
    assert failure["error_type"] == "RuntimeError"
    assert failure["retryable"] is True

    async def successful_evaluation(_sample):
        return FakeRecord(total_tokens=20)

    second = asyncio.run(
        runner.run(
            samples,
            successful_evaluation,
            split="validation",
            retrieval_mode="hybrid",
            retry_failed=True,
        )
    )

    assert second.completed == 1
    assert second.failed == 0
    assert second.attempted == 1
    assert second.total_token_usage.total_tokens == 20
    assert second.total_token_usage.usage_complete is True


def test_duplicate_sample_ids_are_rejected(tmp_path):
    runner = make_runner(tmp_path)

    samples = [make_sample("q1"), make_sample("q1")]

    async def evaluate(_sample):
        return FakeRecord()

    with pytest.raises(ValueError, match="duplicate"):
        asyncio.run(
            runner.run(
                samples,
                evaluate,
                split="validation",
                retrieval_mode="hybrid",
            )
        )


def test_corrupted_checkpoint_is_rejected(tmp_path):
    runner = make_runner(tmp_path)
    runner.output_path.parent.mkdir(parents=True, exist_ok=True)
    runner.output_path.write_text("{invalid json}\n", encoding="utf-8")

    async def evaluate(_sample):
        return FakeRecord()

    with pytest.raises(ValueError, match="checkpoint JSON"):
        asyncio.run(
            runner.run(
                [make_sample("q1")],
                evaluate,
                split="validation",
                retrieval_mode="hybrid",
            )
        )


def test_summary_marks_incomplete_token_usage(tmp_path):
    runner = make_runner(tmp_path)
    samples = [make_sample("q1"), make_sample("q2")]

    async def evaluate(sample):
        if sample.qa.question_id == "q1":
            raise RuntimeError("Unknown API failure")

        return FakeRecord(total_tokens=20)

    summary = asyncio.run(
        runner.run(
            samples,
            evaluate,
            split="validation",
            retrieval_mode="hybrid",
        )
    )

    assert summary.failed == 1
    assert summary.completed == 1
    assert summary.total_token_usage.total_tokens == 20
    assert summary.total_token_usage.usage_complete is False
