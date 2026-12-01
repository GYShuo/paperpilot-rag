from collections.abc import Sequence
from dataclasses import dataclass

from paper_rag.evaluation.qasper_reference import QuestionReferences
from paper_rag.schemas import PaperDocument, SentenceTokenChunk


@dataclass(frozen=True)
class EvidenceScores:
    """Paragraph-level evidence selection scores."""

    precision: float
    recall: float
    f1: float

    predicted_count: int
    reference_count: int
    matched_count: int

    best_reference_index: int


@dataclass(frozen=True)
class EvidenceEvaluation:
    """Evidence scores under text and body-only settings."""

    predicted_evidence: tuple[str, ...]
    text: EvidenceScores
    body: EvidenceScores | None

    body_reference_count: int
    unmatched_text_evidence_count: int


def build_paragraph_index(
    paper: PaperDocument,
) -> dict[tuple[int, int], str]:
    """Map section and paragraph indices to source texts."""

    index: dict[tuple[int, int], str] = {}

    for section in paper.sections:
        for paragraph in section.paragraphs:
            key = (
                section.section_index,
                paragraph.paragraph_index,
            )

            if key in index:
                raise ValueError(f"Duplicate paragraph key: {key}")

            index[key] = paragraph.text

    return index


def project_cited_paragraphs(
    paper: PaperDocument,
    chunks: Sequence[SentenceTokenChunk],
) -> tuple[str, ...]:
    """Map cited chunks back to their original paragraphs."""

    paragraph_index = build_paragraph_index(paper)
    selected: dict[str, None] = {}

    for chunk in chunks:
        if chunk.paper_id != paper.paper_id:
            raise ValueError(f"Chunk belongs to another paper: {chunk.chunk_id}")

        if chunk.split != paper.split:
            raise ValueError(f"Chunk split mismatch: {chunk.chunk_id}")

        if not chunk.spans:
            raise ValueError(f"Chunk has no source spans: {chunk.chunk_id}")

        for span in chunk.spans:
            key = (
                chunk.section_index,
                span.paragraph_index,
            )

            paragraph = paragraph_index.get(key)

            if paragraph is None:
                raise ValueError(f"Unknown source paragraph: {key}")

            if not (0 <= span.start_char < span.end_char <= len(paragraph)):
                raise ValueError(f"Invalid paragraph span: {chunk.chunk_id}")

            selected[paragraph] = None

    return tuple(selected)


def paragraph_scores(
    prediction: Sequence[str],
    reference: Sequence[str],
    reference_index: int = 0,
) -> EvidenceScores:
    """Calculate paragraph-level precision, recall and F1."""

    matched = len(set(prediction) & set(reference))

    if not prediction and not reference:
        precision = recall = f1 = 1.0
    elif matched == 0:
        precision = recall = f1 = 0.0
    else:
        precision = matched / len(prediction)
        recall = matched / len(reference)
        f1 = 2 * precision * recall / (precision + recall)

    return EvidenceScores(
        precision=precision,
        recall=recall,
        f1=f1,
        predicted_count=len(prediction),
        reference_count=len(reference),
        matched_count=matched,
        best_reference_index=reference_index,
    )


def evaluate_evidence(
    paper: PaperDocument,
    chunks: Sequence[SentenceTokenChunk],
    references: QuestionReferences,
) -> EvidenceEvaluation:
    """Evaluate selected paragraphs against human evidence."""

    if references.paper_id != paper.paper_id:
        raise ValueError("Reference paper ID mismatch.")

    if references.split != paper.split:
        raise ValueError("Reference split mismatch.")

    if not references.references:
        raise ValueError("At least one reference is required.")

    predicted = project_cited_paragraphs(
        paper=paper,
        chunks=chunks,
    )

    body_paragraphs = set(build_paragraph_index(paper).values())

    text_scores: list[EvidenceScores] = []
    body_scores: list[EvidenceScores] = []

    unmatched_count = 0

    for index, reference in enumerate(references.references):
        text_evidence = reference.text_evidence

        text_scores.append(
            paragraph_scores(
                prediction=predicted,
                reference=text_evidence,
                reference_index=index,
            )
        )

        if not reference.answerable:
            continue

        matched_body_evidence = tuple(
            dict.fromkeys(text for text in text_evidence if text in body_paragraphs)
        )

        unmatched_count += sum(text not in body_paragraphs for text in text_evidence)

        if not matched_body_evidence:
            continue

        body_scores.append(
            paragraph_scores(
                prediction=predicted,
                reference=matched_body_evidence,
                reference_index=index,
            )
        )

    best_text = max(
        text_scores,
        key=lambda score: score.f1,
    )

    best_body = max(
        body_scores,
        key=lambda score: score.f1,
        default=None,
    )

    return EvidenceEvaluation(
        predicted_evidence=predicted,
        text=best_text,
        body=best_body,
        body_reference_count=len(body_scores),
        unmatched_text_evidence_count=unmatched_count,
    )
