import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from paper_rag.schemas import AnswerAnnotation, QAExample

AnswerType = Literal[
    "extractive",
    "abstractive",
    "boolean",
    "none",
]

REFERENCE_MARKER_PATTERN = re.compile(
    r"\b(?:BIBREF|TABREF|FIGREF|SECREF|EQREF)\d+\b",
    flags=re.IGNORECASE,
)


def has_semantic_content(answer: str) -> bool:
    """Check whether an answer contains content beyond reference markers."""
    cleaned = REFERENCE_MARKER_PATTERN.sub("", answer)

    return any(char.isalnum() for char in cleaned)


@dataclass(frozen=True)
class ReferenceAnswer:
    """One annotator's normalized answer and evidence."""

    annotation_id: str | None
    worker_id: str | None

    answer: str
    answer_type: AnswerType
    answerable: bool

    evidence: tuple[str, ...]

    @property
    def text_evidence(self) -> tuple[str, ...]:
        """Exclude figure and table evidence markers."""
        return tuple(text for text in self.evidence if "FLOAT SELECTED" not in text)


@dataclass(frozen=True)
class QuestionReferences:
    """All reference annotations associated with one question."""

    question_id: str
    paper_id: str
    question: str
    split: str

    references: tuple[ReferenceAnswer, ...]

    @property
    def answers(self) -> tuple[str, ...]:
        return tuple(item.answer for item in self.references)

    @property
    def annotation_count(self) -> int:
        return len(self.references)

    @property
    def answerable_count(self) -> int:
        return sum(item.answerable for item in self.references)

    @property
    def unanswerable_count(self) -> int:
        return self.annotation_count - self.answerable_count

    @property
    def has_answerability_disagreement(self) -> bool:
        return self.answerable_count > 0 and self.unanswerable_count > 0

    @property
    def majority_answerable(self) -> bool | None:
        """Return the majority label, or None for tied annotations."""

        if self.answerable_count > self.unanswerable_count:
            return True

        if self.answerable_count < self.unanswerable_count:
            return False

        return None

    @property
    def ragas_reference(self) -> str | None:
        """Select a fixed, informative reference for RAGAS."""

        if self.majority_answerable is not True:
            return None

        for reference in self.references:
            if reference.answerable and has_semantic_content(reference.answer):
                return reference.answer

        return None


def normalize_reference(
    annotation: AnswerAnnotation,
) -> ReferenceAnswer:
    """Convert a QASPER annotation into its evaluation representation."""

    answer: str
    answer_type: AnswerType

    if annotation.unanswerable is True:
        return ReferenceAnswer(
            annotation_id=annotation.annotation_id,
            worker_id=annotation.worker_id,
            answer="unanswerable",
            answer_type="none",
            answerable=False,
            evidence=(),
        )

    spans = [span.strip() for span in annotation.extractive_spans if span.strip()]

    if spans:
        answer = ", ".join(spans)
        answer_type = "extractive"

    elif annotation.free_form_answer.strip():
        answer = annotation.free_form_answer.strip()
        answer_type = "abstractive"

    elif annotation.yes_no is not None:
        answer = "yes" if annotation.yes_no else "no"
        answer_type = "boolean"

    else:
        raise ValueError(
            f"Annotation does not contain a valid answer: {annotation.annotation_id!r}"
        )

    return ReferenceAnswer(
        annotation_id=annotation.annotation_id,
        worker_id=annotation.worker_id,
        answer=answer,
        answer_type=answer_type,
        answerable=True,
        evidence=tuple(text for text in annotation.evidence if text.strip()),
    )


def build_question_references(
    qa: QAExample,
) -> QuestionReferences:
    """Preserve every valid annotation in its original order."""

    if not qa.answers:
        raise ValueError(f"Question has no answer annotations: {qa.question_id}")

    references = tuple(normalize_reference(annotation) for annotation in qa.answers)

    return QuestionReferences(
        question_id=qa.question_id,
        paper_id=qa.paper_id,
        question=qa.question,
        split=qa.split,
        references=references,
    )


def build_reference_index(
    examples: Sequence[QAExample],
) -> dict[tuple[str, str], QuestionReferences]:
    """Index references by paper ID and question ID."""

    index: dict[tuple[str, str], QuestionReferences] = {}

    for qa in examples:
        key = (qa.paper_id, qa.question_id)

        if key in index:
            raise ValueError(f"Duplicate question key: {key}")

        index[key] = build_question_references(qa)

    return index
