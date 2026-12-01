import json
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Protocol

from paper_rag.evaluation.evidence_metrics import (
    EvidenceEvaluation,
    evaluate_evidence,
)
from paper_rag.evaluation.qasper_metrics import (
    AnswerabilityScores,
    AnswerScores,
    score_answer,
    score_answerability,
)
from paper_rag.evaluation.qasper_reference import (
    QuestionReferences,
    build_question_references,
)
from paper_rag.evaluation.ragas_evaluator import RagasSample, RagasScores
from paper_rag.generation.context_packer import EvidenceBlock
from paper_rag.pipeline.rag_pipeline import RAGResult
from paper_rag.schemas import PaperDocument, QAExample


class RagasEvaluatorProtocol(Protocol):
    async def evaluate(self, sample: RagasSample) -> RagasScores:
        """Evaluate one prepared RAGAS sample."""
        ...


@dataclass(frozen=True)
class ResourceMetrics:
    """Token and latency statistics for one end-to-end RAG sample."""

    retrieval_candidate_count: int
    selected_context_count: int
    citation_count: int

    context_tokens: int
    context_budget: int

    estimated_prompt_tokens: int
    estimated_total_tokens: int

    actual_prompt_tokens: int | None
    actual_completion_tokens: int | None
    actual_total_tokens: int | None

    prompt_estimate_minus_actual: int | None
    actual_budget_exceeded: bool | None

    retrieval_seconds: float
    preparation_seconds: float
    generation_seconds: float
    ragas_evaluation_seconds: float
    evaluation_pipeline_seconds: float
    rag_pipeline_seconds: float
    end_to_end_seconds: float


@dataclass(frozen=True)
class EvaluationRecord:
    """Unified deterministic, RAGAS, citation, and resource evaluation."""

    paper_id: str
    question_id: str
    split: str
    question: str
    retrieval_mode: str
    generation_model: str
    evaluation_model: str | None
    evaluation_embedding_model: str | None

    prediction: str
    predicted_answerable: bool
    citation_ids: tuple[str, ...]
    cited_chunk_ids: tuple[str, ...]

    reference_answers: tuple[str, ...]
    reference_answer_types: tuple[str, ...]
    gold_answerable: bool | None
    ragas_reference: str | None

    answer_scores: AnswerScores
    evidence_scores: EvidenceEvaluation
    answerability_scores: AnswerabilityScores
    ragas_scores: RagasScores
    resource_metrics: ResourceMetrics

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation without API secrets."""

        ragas_metrics: dict[str, Any] = {
            name: asdict(score) for name, score in self.ragas_scores.as_dict().items()
        }
        ragas_metrics["total_seconds"] = self.ragas_scores.total_seconds
        ragas_metrics["total_token_usage"] = asdict(self.ragas_scores.total_token_usage)

        return {
            "schema_version": "1.0",
            "sample": {
                "paper_id": self.paper_id,
                "question_id": self.question_id,
                "split": self.split,
                "question": self.question,
                "retrieval_mode": self.retrieval_mode,
                "models": {
                    "generation": self.generation_model,
                    "evaluation": self.evaluation_model,
                    "evaluation_embedding": self.evaluation_embedding_model,
                },
            },
            "prediction": {
                "answer": self.prediction,
                "answerable": self.predicted_answerable,
                "citation_ids": list(self.citation_ids),
                "cited_chunk_ids": list(self.cited_chunk_ids),
            },
            "references": {
                "answers": list(self.reference_answers),
                "answer_types": list(self.reference_answer_types),
                "majority_answerable": self.gold_answerable,
                "ragas_reference": self.ragas_reference,
            },
            "answer_metrics": asdict(self.answer_scores),
            "evidence_metrics": {
                "predicted_evidence": list(self.evidence_scores.predicted_evidence),
                "text": asdict(self.evidence_scores.text),
                "body": (
                    asdict(self.evidence_scores.body)
                    if self.evidence_scores.body is not None
                    else None
                ),
                "body_reference_count": (self.evidence_scores.body_reference_count),
                "unmatched_text_evidence_count": (
                    self.evidence_scores.unmatched_text_evidence_count
                ),
            },
            "answerability_metrics": asdict(self.answerability_scores),
            "ragas_metrics": ragas_metrics,
            "resource_metrics": asdict(self.resource_metrics),
        }

    def to_json(self, indent: int | None = 2) -> str:
        """Serialize the evaluation record as strict UTF-8-compatible JSON."""

        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=indent,
            allow_nan=False,
        )


class EvaluationPipeline:
    """Coordinate all evaluation metrics for one completed RAG request."""

    def __init__(
        self,
        ragas_evaluator: RagasEvaluatorProtocol,
        evaluation_model: str | None = None,
        evaluation_embedding_model: str | None = None,
    ) -> None:
        self.ragas_evaluator = ragas_evaluator
        self.evaluation_model = evaluation_model
        self.evaluation_embedding_model = evaluation_embedding_model

    @staticmethod
    def _validate_inputs(
        qa: QAExample,
        paper: PaperDocument,
        rag_result: RAGResult,
    ) -> dict[str, EvidenceBlock]:
        """Validate source alignment and ensure citations came from packed context."""

        if qa.paper_id != paper.paper_id:
            raise ValueError("QA and paper IDs do not match.")

        if qa.split != paper.split:
            raise ValueError("QA and paper splits do not match.")

        if rag_result.paper_id != qa.paper_id:
            raise ValueError("RAG result and QA paper IDs do not match.")

        if rag_result.question.strip() != qa.question.strip():
            raise ValueError("RAG result and QA questions do not match.")

        ranked_items: dict[str, Any] = {}

        for item in rag_result.ranked_results:
            chunk = item.chunk

            if chunk.paper_id != paper.paper_id or chunk.split != paper.split:
                raise ValueError("Retrieved chunk belongs to another paper or split.")

            if chunk.chunk_id in ranked_items:
                raise ValueError(f"Duplicate retrieved chunk ID: {chunk.chunk_id}")

            ranked_items[chunk.chunk_id] = item

        packed = rag_result.prepared_prompt.packed_context

        if packed.candidate_count != len(rag_result.ranked_results):
            raise ValueError("Packed candidate count does not match retrieval results.")

        selected_by_id: dict[str, EvidenceBlock] = {}
        selected_chunk_ids: set[str] = set()

        for block in packed.selected:
            if not block.evidence_id.strip():
                raise ValueError("Packed evidence ID must not be empty.")

            if block.evidence_id in selected_by_id:
                raise ValueError(f"Duplicate packed evidence ID: {block.evidence_id}")

            chunk = block.chunk

            if chunk.chunk_id in selected_chunk_ids:
                raise ValueError(f"Duplicate packed chunk ID: {chunk.chunk_id}")

            if chunk.paper_id != paper.paper_id or chunk.split != paper.split:
                raise ValueError("Packed chunk belongs to another paper or split.")

            ranked_item = ranked_items.get(chunk.chunk_id)

            if ranked_item is None or ranked_item.chunk != chunk:
                raise ValueError(
                    "Packed chunk is not aligned with retrieval results: "
                    f"{chunk.chunk_id}"
                )

            if (
                block.retrieval_rank != ranked_item.rank
                or block.score != ranked_item.score
            ):
                raise ValueError(f"Packed ranking metadata mismatch: {chunk.chunk_id}")

            selected_by_id[block.evidence_id] = block
            selected_chunk_ids.add(chunk.chunk_id)

        expected_context = "\n\n".join(block.render() for block in packed.selected)
        if packed.text != expected_context:
            raise ValueError("Packed context text does not match selected evidence.")

        answer = rag_result.answer
        citation_ids = [block.evidence_id for block in answer.citations]

        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("RAG answer contains duplicate citation IDs.")

        if answer.answerable and not answer.citations:
            raise ValueError("An answerable response must contain citations.")

        if not answer.answerable and (
            answer.answer != "unanswerable" or answer.citations
        ):
            raise ValueError("Invalid unanswerable response contract.")

        for citation in answer.citations:
            packed_block = selected_by_id.get(citation.evidence_id)

            if packed_block is None:
                raise ValueError(
                    f"Citation is not present in packed context: {citation.evidence_id}"
                )

            if packed_block != citation:
                raise ValueError(
                    "Citation metadata differs from packed context: "
                    f"{citation.evidence_id}"
                )

        return selected_by_id

    async def evaluate(
        self,
        qa: QAExample,
        paper: PaperDocument,
        rag_result: RAGResult,
    ) -> EvaluationRecord:
        """Evaluate one RAG result against all available QASPER annotations."""

        start = perf_counter()
        selected_by_id = self._validate_inputs(qa, paper, rag_result)
        references: QuestionReferences = build_question_references(qa)

        answer_scores = score_answer(
            prediction=rag_result.answer.answer,
            references=references,
        )

        answerability_scores = score_answerability(
            [(references.majority_answerable, rag_result.answer.answerable)]
        )

        cited_chunks = tuple(citation.chunk for citation in rag_result.answer.citations)
        evidence_scores = evaluate_evidence(
            paper=paper,
            chunks=cited_chunks,
            references=references,
        )

        packed = rag_result.prepared_prompt.packed_context
        ragas_sample = RagasSample(
            user_input=qa.question,
            response=rag_result.answer.answer,
            retrieved_contexts=tuple(
                block.render() for block in selected_by_id.values()
            ),
            reference=references.ragas_reference,
            answerable=rag_result.answer.answerable,
        )
        ragas_scores = await self.ragas_evaluator.evaluate(ragas_sample)
        evaluation_seconds = perf_counter() - start

        generation = rag_result.generation
        prepared = rag_result.prepared_prompt
        resources = ResourceMetrics(
            retrieval_candidate_count=len(rag_result.ranked_results),
            selected_context_count=len(packed.selected),
            citation_count=len(rag_result.answer.citations),
            context_tokens=packed.token_count,
            context_budget=packed.budget,
            estimated_prompt_tokens=prepared.estimated_prompt_tokens,
            estimated_total_tokens=prepared.estimated_total_tokens,
            actual_prompt_tokens=generation.prompt_tokens,
            actual_completion_tokens=generation.completion_tokens,
            actual_total_tokens=generation.total_tokens,
            prompt_estimate_minus_actual=(rag_result.prompt_estimate_minus_actual),
            actual_budget_exceeded=rag_result.actual_budget_exceeded,
            retrieval_seconds=rag_result.retrieval_seconds,
            preparation_seconds=rag_result.preparation_seconds,
            generation_seconds=generation.latency_seconds,
            ragas_evaluation_seconds=ragas_scores.total_seconds,
            evaluation_pipeline_seconds=evaluation_seconds,
            rag_pipeline_seconds=rag_result.total_seconds,
            end_to_end_seconds=rag_result.total_seconds + evaluation_seconds,
        )

        return EvaluationRecord(
            paper_id=qa.paper_id,
            question_id=qa.question_id,
            split=qa.split,
            question=qa.question,
            retrieval_mode=rag_result.retrieval_mode,
            generation_model=rag_result.generation.model,
            evaluation_model=self.evaluation_model,
            evaluation_embedding_model=self.evaluation_embedding_model,
            prediction=rag_result.answer.answer,
            predicted_answerable=rag_result.answer.answerable,
            citation_ids=rag_result.answer.citation_ids,
            cited_chunk_ids=tuple(
                citation.chunk.chunk_id for citation in rag_result.answer.citations
            ),
            reference_answers=references.answers,
            reference_answer_types=tuple(
                reference.answer_type for reference in references.references
            ),
            gold_answerable=references.majority_answerable,
            ragas_reference=references.ragas_reference,
            answer_scores=answer_scores,
            evidence_scores=evidence_scores,
            answerability_scores=answerability_scores,
            ragas_scores=ragas_scores,
            resource_metrics=resources,
        )
