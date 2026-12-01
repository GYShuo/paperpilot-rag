from __future__ import annotations

import asyncio
import json
import math
import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from paper_rag.evaluation.token_usage import TokenUsage
from paper_rag.schemas import PaperDocument, QAExample


class EvaluationRecordProtocol(Protocol):
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible evaluation record."""


@dataclass(frozen=True)
class BatchSample:
    """One QA sample and its source paper."""

    qa: QAExample
    paper: PaperDocument


@dataclass(frozen=True)
class BatchEvaluationSummary:
    """Summary of one batch evaluation run."""

    split: str
    retrieval_mode: str
    total_samples: int
    completed: int
    partial: int
    failed: int
    pending: int
    attempted: int
    skipped_existing: int
    elapsed_seconds: float
    total_token_usage: TokenUsage

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "split": self.split,
            "retrieval_mode": self.retrieval_mode,
            "total_samples": self.total_samples,
            "completed": self.completed,
            "partial": self.partial,
            "failed": self.failed,
            "pending": self.pending,
            "attempted": self.attempted,
            "skipped_existing": self.skipped_existing,
            "elapsed_seconds": self.elapsed_seconds,
            "total_token_usage": asdict(self.total_token_usage),
        }


EvaluateOne = Callable[[BatchSample], Awaitable[EvaluationRecordProtocol]]
ProgressCallback = Callable[[int, int, BatchSample, str], None]

_VALID_STATUSES = frozenset({"completed", "partial", "failed"})

_METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)

_EXPECTED_SKIPS = frozenset(
    {
        "model_abstained",
        "no_retrieved_contexts",
        "no_eligible_reference",
        "empty_context_policy",
    }
)


class BatchEvaluationRunner:
    """Run sequential batch evaluation with JSONL checkpoints and recovery."""

    def __init__(
        self,
        output_path: Path,
        failure_path: Path,
        summary_path: Path,
    ) -> None:
        paths = {
            output_path.resolve(),
            failure_path.resolve(),
            summary_path.resolve(),
        }
        if len(paths) != 3:
            raise ValueError("Output, failure, and summary paths must be distinct.")

        self.output_path = output_path
        self.failure_path = failure_path
        self.summary_path = summary_path

    @staticmethod
    def _sample_key(sample: BatchSample) -> tuple[str, str]:
        paper_id = sample.qa.paper_id
        question_id = sample.qa.question_id

        if not paper_id or not question_id:
            raise ValueError("Paper ID and question ID must not be empty.")

        return paper_id, question_id

    @staticmethod
    def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )

        with path.open("a", encoding="utf-8") as file:
            file.write(serialized + "\n")
            file.flush()
            os.fsync(file.fileno())

    def _load_latest_results(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Load the latest attempt for every sample."""

        latest: dict[tuple[str, str], dict[str, Any]] = {}

        if not self.output_path.exists():
            return latest

        with self.output_path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid checkpoint JSON at line {line_number}."
                    ) from exc

                if not isinstance(payload, dict):
                    raise TypeError(f"Checkpoint line {line_number} must be an object.")

                sample = payload.get("sample")
                if not isinstance(sample, dict):
                    raise TypeError(
                        f"Sample identity at line {line_number} must be an object."
                    )

                paper_id = sample.get("paper_id")
                question_id = sample.get("question_id")

                if not isinstance(paper_id, str) or not isinstance(question_id, str):
                    raise TypeError(
                        f"Sample identity at line {line_number} must contain string IDs."
                    )

                if not paper_id or not question_id:
                    raise ValueError(
                        f"Sample identity at line {line_number} contains an empty ID."
                    )

                status = payload.get("batch_status")
                if status not in _VALID_STATUSES:
                    raise ValueError(f"Invalid batch status at line {line_number}.")

                latest[(paper_id, question_id)] = payload

        return latest

    @staticmethod
    def _classify_record(
        record: EvaluationRecordProtocol,
    ) -> tuple[str, list[str]]:
        """Distinguish complete evaluation from partial metric failures."""

        payload = record.to_dict()
        ragas_metrics = payload.get("ragas_metrics")

        if not isinstance(ragas_metrics, dict):
            return "partial", ["missing_ragas_metrics"]

        reasons: list[str] = []

        for metric_name in _METRIC_NAMES:
            metric = ragas_metrics.get(metric_name)

            if not isinstance(metric, dict):
                reasons.append(f"{metric_name}:missing")
                continue

            status = metric.get("status")
            reason = metric.get("reason")

            if status == "error":
                reasons.append(f"{metric_name}:{reason or 'error'}")
            elif status == "skipped" and reason not in _EXPECTED_SKIPS:
                reasons.append(f"{metric_name}:skipped:{reason}")
            elif status not in {"ok", "skipped"}:
                reasons.append(f"{metric_name}:invalid_status")

        return ("partial", reasons) if reasons else ("completed", [])

    @staticmethod
    def _usage_from_record(payload: dict[str, Any]) -> TokenUsage | None:
        record = payload.get("record")

        if not isinstance(record, dict):
            return None

        ragas_metrics = record.get("ragas_metrics")
        if not isinstance(ragas_metrics, dict):
            return None

        raw = ragas_metrics.get("total_token_usage")
        if not isinstance(raw, dict):
            return None

        try:
            return TokenUsage(
                api_call_count=raw["api_call_count"],
                response_count=raw["response_count"],
                failed_call_count=raw["failed_call_count"],
                unanswered_call_count=raw["unanswered_call_count"],
                usage_report_count=raw["usage_report_count"],
                input_tokens=raw["input_tokens"],
                output_tokens=raw["output_tokens"],
                total_tokens=raw["total_tokens"],
                usage_complete=raw["usage_complete"],
            )
        except (KeyError, TypeError, ValueError):
            return None

    def _write_summary(self, summary: BatchEvaluationSummary) -> None:
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = self.summary_path.with_name(f"{self.summary_path.name}.tmp")

        serialized = json.dumps(
            summary.to_dict(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        temporary_path.write_text(serialized + "\n", encoding="utf-8")
        temporary_path.replace(self.summary_path)

    def _build_summary(
        self,
        *,
        samples: Sequence[BatchSample],
        latest: dict[tuple[str, str], dict[str, Any]],
        split: str,
        retrieval_mode: str,
        attempted: int,
        skipped_existing: int,
        elapsed_seconds: float,
    ) -> BatchEvaluationSummary:
        selected_results = [latest.get(self._sample_key(sample)) for sample in samples]

        statuses = [
            item["batch_status"] for item in selected_results if item is not None
        ]

        usages: list[TokenUsage] = []
        unknown_usage = False

        for item in selected_results:
            if item is None:
                unknown_usage = True
                continue

            usage = self._usage_from_record(item)

            if usage is None:
                unknown_usage = True
            else:
                usages.append(usage)

        total_usage = TokenUsage.combine(usages)

        if unknown_usage:
            total_usage = replace(total_usage, usage_complete=False)

        return BatchEvaluationSummary(
            split=split,
            retrieval_mode=retrieval_mode,
            total_samples=len(samples),
            completed=statuses.count("completed"),
            partial=statuses.count("partial"),
            failed=statuses.count("failed"),
            pending=len(samples) - len(statuses),
            attempted=attempted,
            skipped_existing=skipped_existing,
            elapsed_seconds=elapsed_seconds,
            total_token_usage=total_usage,
        )

    async def run(
        self,
        samples: Sequence[BatchSample],
        evaluate_one: EvaluateOne,
        *,
        split: str,
        retrieval_mode: str,
        retry_failed: bool = False,
        delay_seconds: float = 0.0,
        progress_callback: ProgressCallback | None = None,
    ) -> BatchEvaluationSummary:
        """Evaluate samples sequentially and persist every completed attempt."""

        if not math.isfinite(delay_seconds) or delay_seconds < 0:
            raise ValueError("Delay must be a finite non-negative number.")

        sample_list = tuple(samples)
        keys = [self._sample_key(sample) for sample in sample_list]

        if len(keys) != len(set(keys)):
            raise ValueError("Batch contains duplicate paper/question IDs.")

        latest = self._load_latest_results()
        attempted = 0
        skipped_existing = 0
        start = perf_counter()

        for index, sample in enumerate(sample_list, start=1):
            key = self._sample_key(sample)
            previous = latest.get(key)

            if previous is not None and (
                previous["batch_status"] == "completed" or not retry_failed
            ):
                skipped_existing += 1

                if progress_callback is not None:
                    progress_callback(
                        index,
                        len(sample_list),
                        sample,
                        "skipped",
                    )
                continue

            attempt = previous.get("attempt", 0) + 1 if previous is not None else 1
            attempted += 1

            timestamp = datetime.now(UTC).isoformat()

            try:
                record = await evaluate_one(sample)
                record_payload = record.to_dict()
                status, reasons = self._classify_record(record)

                result_payload = {
                    "batch_status": status,
                    "attempt": attempt,
                    "timestamp": timestamp,
                    "sample": {
                        "paper_id": key[0],
                        "question_id": key[1],
                    },
                    "failure_reasons": reasons,
                    "record": record_payload,
                }

                self._append_jsonl(self.output_path, result_payload)
                latest[key] = result_payload

                if status == "partial":
                    self._append_jsonl(
                        self.failure_path,
                        {
                            "timestamp": timestamp,
                            "sample": result_payload["sample"],
                            "attempt": attempt,
                            "error_type": "PartialEvaluation",
                            "error": "; ".join(reasons),
                            "retryable": True,
                        },
                    )

            except Exception as exc:  # noqa: BLE001
                result_payload = {
                    "batch_status": "failed",
                    "attempt": attempt,
                    "timestamp": timestamp,
                    "sample": {
                        "paper_id": key[0],
                        "question_id": key[1],
                    },
                    "failure_reasons": [type(exc).__name__],
                    "record": None,
                }

                self._append_jsonl(self.output_path, result_payload)
                self._append_jsonl(
                    self.failure_path,
                    {
                        "timestamp": timestamp,
                        "sample": result_payload["sample"],
                        "attempt": attempt,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "retryable": True,
                    },
                )
                latest[key] = result_payload
                status = "failed"

            if progress_callback is not None:
                progress_callback(
                    index,
                    len(sample_list),
                    sample,
                    status,
                )

            if delay_seconds > 0 and index < len(sample_list):
                await asyncio.sleep(delay_seconds)

        summary = self._build_summary(
            samples=sample_list,
            latest=latest,
            split=split,
            retrieval_mode=retrieval_mode,
            attempted=attempted,
            skipped_existing=skipped_existing,
            elapsed_seconds=perf_counter() - start,
        )

        self._write_summary(summary)
        return summary
