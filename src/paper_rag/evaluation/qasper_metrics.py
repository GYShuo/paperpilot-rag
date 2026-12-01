import re
import string
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from paper_rag.evaluation.qasper_reference import (
    AnswerType,
    QuestionReferences,
)

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
ARTICLE_PATTERN = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """Normalize text using the QASPER evaluation rules."""
    text = text.lower()
    text = text.translate(PUNCTUATION_TABLE)
    text = ARTICLE_PATTERN.sub(" ", text)
    return " ".join(text.split())


def token_f1(prediction: str, reference: str) -> float:
    """Calculate QASPER token-level F1."""
    prediction_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()

    common = Counter(prediction_tokens) & Counter(reference_tokens)
    matched = sum(common.values())

    if matched == 0:
        return 0.0

    precision = matched / len(prediction_tokens)
    recall = matched / len(reference_tokens)

    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> float:
    """Calculate normalized exact match."""
    return float(normalize_answer(prediction) == normalize_answer(reference))


@dataclass(frozen=True)
class AnswerScores:
    """Answer scores against multiple human references."""

    f1: float
    exact_match: float
    best_reference_index: int
    best_reference_type: AnswerType


def score_answer(
    prediction: str,
    references: QuestionReferences,
) -> AnswerScores:
    """Use the maximum score across all reference answers."""
    if not references.references:
        raise ValueError("At least one reference is required.")

    f1_scores = [
        token_f1(prediction, reference.answer) for reference in references.references
    ]

    em_scores = [
        exact_match(prediction, reference.answer) for reference in references.references
    ]

    best_index = max(
        range(len(f1_scores)),
        key=f1_scores.__getitem__,
    )

    return AnswerScores(
        f1=f1_scores[best_index],
        exact_match=max(em_scores),
        best_reference_index=best_index,
        best_reference_type=(references.references[best_index].answer_type),
    )


@dataclass(frozen=True)
class AnswerabilityScores:
    """Binary classification scores with unanswerable as positive."""

    total_count: int
    evaluated_count: int
    excluded_count: int

    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int

    accuracy: float | None
    precision: float | None
    recall: float | None
    f1: float | None


def score_answerability(
    labels: Sequence[tuple[bool | None, bool]],
) -> AnswerabilityScores:
    """Evaluate majority gold labels and predicted answerability."""

    tp = fp = tn = fn = 0
    excluded = 0

    for gold, prediction in labels:
        if gold is None:
            excluded += 1
            continue

        gold_unanswerable = not gold
        predicted_unanswerable = not prediction

        if gold_unanswerable and predicted_unanswerable:
            tp += 1
        elif not gold_unanswerable and predicted_unanswerable:
            fp += 1
        elif not gold_unanswerable and not predicted_unanswerable:
            tn += 1
        else:
            fn += 1

    evaluated = tp + fp + tn + fn

    if evaluated == 0:
        accuracy = precision = recall = f1 = None
    else:
        accuracy = (tp + tn) / evaluated
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

    return AnswerabilityScores(
        total_count=len(labels),
        evaluated_count=evaluated,
        excluded_count=excluded,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
    )
