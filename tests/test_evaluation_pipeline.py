import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from paper_rag.evaluation.evaluation_pipeline import EvaluationPipeline
from paper_rag.evaluation.ragas_evaluator import MetricScore, RagasScores
from paper_rag.generation.answer_parser import ValidatedAnswer
from paper_rag.generation.context_packer import EvidenceBlock, PackedContext
from paper_rag.generation.llm_client import GenerationResult
from paper_rag.generation.prompt_builder import PreparedPrompt
from paper_rag.pipeline.rag_pipeline import RAGResult
from paper_rag.schemas import (
    AnswerAnnotation,
    ChunkSpan,
    PaperDocument,
    PaperParagraph,
    PaperSection,
    QAExample,
    SentenceTokenChunk,
)


class FakeRagasEvaluator:
    def __init__(self):
        self.sample = None

    async def evaluate(self, sample):
        self.sample = sample
        return RagasScores(
            faithfulness=MetricScore(1.0, "ok", 0.1),
            answer_relevancy=MetricScore(0.9, "ok", 0.2),
            context_precision=MetricScore(1.0, "ok", 0.3),
            context_recall=MetricScore(1.0, "ok", 0.4),
            total_seconds=1.0,
        )


def make_chunk(chunk_id, paragraph_index, text):
    return SentenceTokenChunk(
        chunk_id=chunk_id,
        paper_id="paper-1",
        split="validation",
        section_index=0,
        section_name="Methods",
        text=text,
        spans=[
            ChunkSpan(
                paragraph_index=paragraph_index,
                start_char=0,
                end_char=len(text),
                chunk_start=0,
                chunk_end=len(text),
            )
        ],
        token_count=5,
        sentence_count=1,
    )


def make_inputs():
    paper = PaperDocument(
        paper_id="paper-1",
        title="Test paper",
        abstract="A test abstract.",
        split="validation",
        sections=[
            PaperSection(
                section_index=0,
                section_name="Methods",
                paragraphs=[
                    PaperParagraph(
                        paragraph_index=0,
                        text="The model uses Adam.",
                    ),
                    PaperParagraph(
                        paragraph_index=1,
                        text="The learning rate is 0.0001.",
                    ),
                    PaperParagraph(
                        paragraph_index=2,
                        text="We use three benchmark datasets.",
                    ),
                ],
            )
        ],
    )
    qa = QAExample(
        paper_id="paper-1",
        question_id="question-1",
        question="Which optimizer was used?",
        split="validation",
        answers=[
            AnswerAnnotation(
                free_form_answer="Adam optimizer",
                evidence=["The model uses Adam."],
            )
        ],
    )

    chunks = (
        make_chunk("chunk-1", 0, "The model uses Adam."),
        make_chunk("chunk-2", 1, "The learning rate is 0.0001."),
        make_chunk("chunk-3", 2, "We use three benchmark datasets."),
    )
    blocks = (
        EvidenceBlock("E1", 1, 0.9, chunks[0]),
        EvidenceBlock("E2", 2, 0.8, chunks[1]),
    )
    packed = PackedContext(
        selected=blocks,
        text="\n\n".join(block.render() for block in blocks),
        token_count=20,
        budget=2048,
        candidate_count=3,
        oversized_candidates=0,
    )
    prepared = PreparedPrompt([], packed, 300, 4096, 1536)
    generation = GenerationResult(
        model="openai/gpt-oss-120b",
        raw_text=('{"answer":"Adam optimizer","answerable":true,"citations":["E1"]}'),
        data={
            "answer": "Adam optimizer",
            "answerable": True,
            "citations": ["E1"],
        },
        prompt_tokens=300,
        completion_tokens=50,
        total_tokens=350,
        latency_seconds=1.2,
        finish_reason="stop",
    )
    answer = ValidatedAnswer("Adam optimizer", True, (blocks[0],))
    ranked_results = tuple(
        SimpleNamespace(rank=index, score=score, chunk=chunk)
        for index, (score, chunk) in enumerate(
            zip((0.9, 0.8, 0.7), chunks, strict=True),
            start=1,
        )
    )
    rag_result = RAGResult(
        paper_id="paper-1",
        question=qa.question,
        retrieval_mode="hybrid",
        ranked_results=ranked_results,
        prepared_prompt=prepared,
        generation=generation,
        answer=answer,
        retrieval_seconds=0.1,
        preparation_seconds=0.02,
        total_seconds=1.32,
    )
    return qa, paper, rag_result


def evaluate_sample(qa, paper, rag_result, evaluator=None):
    evaluator = evaluator or FakeRagasEvaluator()
    pipeline = EvaluationPipeline(evaluator)
    return asyncio.run(pipeline.evaluate(qa, paper, rag_result)), evaluator


def test_unified_pipeline_combines_all_metrics():
    qa, paper, rag_result = make_inputs()
    evaluator = FakeRagasEvaluator()
    pipeline = EvaluationPipeline(
        evaluator,
        evaluation_model="openai/gpt-oss-20b",
        evaluation_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )

    record = asyncio.run(pipeline.evaluate(qa, paper, rag_result))

    assert record.answer_scores.f1 == 1.0
    assert record.answer_scores.exact_match == 1.0
    assert record.evidence_scores.text.f1 == 1.0
    assert record.evidence_scores.body is not None
    assert record.evidence_scores.body.f1 == 1.0
    assert record.answerability_scores.accuracy == 1.0
    assert record.ragas_scores.faithfulness.value == 1.0
    assert record.ragas_scores.answer_relevancy.value == 0.9
    assert record.ragas_scores.context_precision.value == 1.0
    assert record.ragas_scores.context_recall.value == 1.0
    assert record.generation_model == "openai/gpt-oss-120b"
    assert record.evaluation_model == "openai/gpt-oss-20b"


def test_ragas_receives_all_selected_contexts_not_only_citations():
    qa, paper, rag_result = make_inputs()
    _, evaluator = evaluate_sample(qa, paper, rag_result)

    assert len(evaluator.sample.retrieved_contexts) == 2
    assert "The model uses Adam." in evaluator.sample.retrieved_contexts[0]
    assert "The learning rate is 0.0001." in evaluator.sample.retrieved_contexts[1]
    assert all(
        "three benchmark datasets" not in item
        for item in evaluator.sample.retrieved_contexts
    )
    assert len(rag_result.answer.citations) == 1


def test_only_final_citations_are_used_for_evidence_metrics():
    qa, paper, rag_result = make_inputs()
    record, _ = evaluate_sample(qa, paper, rag_result)

    assert record.citation_ids == ("E1",)
    assert record.cited_chunk_ids == ("chunk-1",)
    assert record.evidence_scores.predicted_evidence == ("The model uses Adam.",)


def test_resource_metrics_are_preserved():
    qa, paper, rag_result = make_inputs()
    record, _ = evaluate_sample(qa, paper, rag_result)
    resources = record.resource_metrics

    assert resources.retrieval_candidate_count == 3
    assert resources.selected_context_count == 2
    assert resources.citation_count == 1
    assert resources.context_tokens == 20
    assert resources.context_budget == 2048
    assert resources.estimated_prompt_tokens == 300
    assert resources.estimated_total_tokens == 1836
    assert resources.actual_prompt_tokens == 300
    assert resources.actual_completion_tokens == 50
    assert resources.actual_total_tokens == 350
    assert resources.prompt_estimate_minus_actual == 0
    assert resources.actual_budget_exceeded is False
    assert resources.retrieval_seconds == 0.1
    assert resources.preparation_seconds == 0.02
    assert resources.generation_seconds == 1.2
    assert resources.ragas_evaluation_seconds == 1.0
    assert resources.rag_pipeline_seconds == 1.32
    assert resources.end_to_end_seconds >= 1.32


def test_evaluation_record_serializes_to_valid_json():
    qa, paper, rag_result = make_inputs()
    pipeline = EvaluationPipeline(
        FakeRagasEvaluator(),
        evaluation_model="openai/gpt-oss-20b",
        evaluation_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )
    record = asyncio.run(pipeline.evaluate(qa, paper, rag_result))
    payload = json.loads(record.to_json())

    assert payload["schema_version"] == "1.0"
    assert payload["sample"]["question_id"] == "question-1"
    assert payload["sample"]["models"]["generation"] == "openai/gpt-oss-120b"
    assert payload["sample"]["models"]["evaluation"] == "openai/gpt-oss-20b"
    assert payload["prediction"]["citation_ids"] == ["E1"]
    assert payload["references"]["answers"] == ["Adam optimizer"]
    assert payload["ragas_metrics"]["faithfulness"]["value"] == 1.0
    assert payload["resource_metrics"]["actual_total_tokens"] == 350


def test_rejects_mismatched_question():
    qa, paper, rag_result = make_inputs()
    rag_result = replace(rag_result, question="A different question")

    with pytest.raises(ValueError, match="questions do not match"):
        evaluate_sample(qa, paper, rag_result)


def test_rejects_mismatched_paper():
    qa, paper, rag_result = make_inputs()
    paper = paper.model_copy(update={"paper_id": "another-paper"})

    with pytest.raises(ValueError, match="IDs do not match"):
        evaluate_sample(qa, paper, rag_result)


def test_rejects_citation_not_in_packed_context():
    qa, paper, rag_result = make_inputs()
    invalid_citation = EvidenceBlock(
        "E99",
        1,
        0.9,
        rag_result.answer.citations[0].chunk,
    )
    invalid_answer = replace(rag_result.answer, citations=(invalid_citation,))
    rag_result = replace(rag_result, answer=invalid_answer)

    with pytest.raises(ValueError, match="not present in packed context"):
        evaluate_sample(qa, paper, rag_result)


def test_tied_answerability_is_excluded_from_answerability_metrics():
    qa, paper, rag_result = make_inputs()
    qa = qa.model_copy(
        update={
            "answers": [
                AnswerAnnotation(unanswerable=True),
                AnswerAnnotation(
                    free_form_answer="Adam optimizer",
                    evidence=["The model uses Adam."],
                ),
            ]
        }
    )
    record, evaluator = evaluate_sample(qa, paper, rag_result)

    assert record.gold_answerable is None
    assert record.answerability_scores.evaluated_count == 0
    assert record.answerability_scores.accuracy is None
    assert record.ragas_reference is None
    assert evaluator.sample.reference is None


def test_rejects_packed_candidate_count_mismatch():
    qa, paper, rag_result = make_inputs()
    packed = replace(rag_result.prepared_prompt.packed_context, candidate_count=2)
    prepared = replace(rag_result.prepared_prompt, packed_context=packed)
    rag_result = replace(rag_result, prepared_prompt=prepared)

    with pytest.raises(ValueError, match="candidate count"):
        evaluate_sample(qa, paper, rag_result)


def test_rejects_packed_context_text_mismatch():
    qa, paper, rag_result = make_inputs()
    packed = replace(
        rag_result.prepared_prompt.packed_context,
        text="different prompt context",
    )
    prepared = replace(rag_result.prepared_prompt, packed_context=packed)
    rag_result = replace(rag_result, prepared_prompt=prepared)

    with pytest.raises(ValueError, match="context text"):
        evaluate_sample(qa, paper, rag_result)


def test_rejects_packed_retrieval_rank_mismatch():
    qa, paper, rag_result = make_inputs()
    original = rag_result.prepared_prompt.packed_context
    block = replace(original.selected[0], retrieval_rank=2)
    packed = replace(
        original,
        selected=(block, *original.selected[1:]),
        text="\n\n".join([block.render(), original.selected[1].render()]),
    )
    prepared = replace(rag_result.prepared_prompt, packed_context=packed)
    rag_result = replace(rag_result, prepared_prompt=prepared)

    with pytest.raises(ValueError, match="ranking metadata"):
        evaluate_sample(qa, paper, rag_result)
