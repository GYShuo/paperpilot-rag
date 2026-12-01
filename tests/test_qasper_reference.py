import pytest

from paper_rag.evaluation.qasper_reference import (
    build_question_references,
    build_reference_index,
    has_semantic_content,
    normalize_reference,
)
from paper_rag.schemas import AnswerAnnotation, QAExample


def make_qa(
    answers: list[AnswerAnnotation],
    paper_id: str = "paper-1",
    question_id: str = "question-1",
) -> QAExample:
    return QAExample(
        paper_id=paper_id,
        question_id=question_id,
        question="Which optimizer was used?",
        split="validation",
        answers=answers,
    )


def make_answer(text: str = "Adam") -> AnswerAnnotation:
    return AnswerAnnotation(
        free_form_answer=text,
        evidence=["The model uses Adam."],
    )


def make_unanswerable() -> AnswerAnnotation:
    return AnswerAnnotation(unanswerable=True)


@pytest.mark.parametrize(
    ("annotation", "expected_answer", "expected_type", "answerable"),
    [
        (
            AnswerAnnotation(extractive_spans=["Adam", "SGD"]),
            "Adam, SGD",
            "extractive",
            True,
        ),
        (
            AnswerAnnotation(free_form_answer="Adam optimizer"),
            "Adam optimizer",
            "abstractive",
            True,
        ),
        (
            AnswerAnnotation(yes_no=True),
            "yes",
            "boolean",
            True,
        ),
        (
            AnswerAnnotation(yes_no=False),
            "no",
            "boolean",
            True,
        ),
        (
            AnswerAnnotation(unanswerable=True),
            "unanswerable",
            "none",
            False,
        ),
    ],
)
def test_normalize_answer_types(
    annotation,
    expected_answer,
    expected_type,
    answerable,
):
    result = normalize_reference(annotation)

    assert result.answer == expected_answer
    assert result.answer_type == expected_type
    assert result.answerable is answerable


def test_unanswerable_takes_priority():
    annotation = AnswerAnnotation(
        unanswerable=True,
        extractive_spans=["Adam"],
        free_form_answer="Adam optimizer",
        yes_no=True,
        evidence=["Some evidence"],
    )

    result = normalize_reference(annotation)

    assert result.answer == "unanswerable"
    assert result.answerable is False
    assert result.evidence == ()


def test_extractive_takes_priority_over_free_form():
    annotation = AnswerAnnotation(
        extractive_spans=["Adam"],
        free_form_answer="Adam optimizer",
        yes_no=True,
    )

    result = normalize_reference(annotation)

    assert result.answer == "Adam"
    assert result.answer_type == "extractive"


def test_free_form_takes_priority_over_boolean():
    annotation = AnswerAnnotation(
        free_form_answer="Adam optimizer",
        yes_no=True,
    )

    result = normalize_reference(annotation)

    assert result.answer == "Adam optimizer"
    assert result.answer_type == "abstractive"


def test_preserves_annotation_metadata():
    annotation = AnswerAnnotation(
        annotation_id="annotation-1",
        worker_id="worker-1",
        free_form_answer="Adam",
        evidence=["First paragraph", "Second paragraph"],
    )

    result = normalize_reference(annotation)

    assert result.annotation_id == "annotation-1"
    assert result.worker_id == "worker-1"
    assert result.evidence == (
        "First paragraph",
        "Second paragraph",
    )


def test_filters_float_markers_only_for_text_evidence():
    annotation = AnswerAnnotation(
        free_form_answer="Adam",
        evidence=[
            "First paragraph",
            "FLOAT SELECTED: Table 1",
            "Second paragraph",
        ],
    )

    result = normalize_reference(annotation)

    assert len(result.evidence) == 3
    assert result.text_evidence == (
        "First paragraph",
        "Second paragraph",
    )


@pytest.mark.parametrize(
    "annotation",
    [
        AnswerAnnotation(),
        AnswerAnnotation(unanswerable=False),
        AnswerAnnotation(free_form_answer="   "),
        AnswerAnnotation(extractive_spans=["", "   "]),
    ],
)
def test_rejects_invalid_annotations(annotation):
    with pytest.raises(ValueError, match="does not contain a valid answer"):
        normalize_reference(annotation)


def test_preserves_all_references_and_order():
    qa = make_qa(
        [
            make_answer("Adam"),
            make_answer("Adam optimizer"),
            make_answer("Adam"),
        ]
    )

    result = build_question_references(qa)

    assert result.answers == (
        "Adam",
        "Adam optimizer",
        "Adam",
    )
    assert result.annotation_count == 3
    assert result.answerable_count == 3
    assert result.unanswerable_count == 0
    assert result.has_answerability_disagreement is False


@pytest.mark.parametrize(
    (
        "labels",
        "expected_majority",
        "expected_disagreement",
        "expected_ragas_reference",
    ),
    [
        ((True, True), True, False, "Adam"),
        ((False, True, True), True, True, "Adam"),
        ((False, False, True), False, True, None),
        ((False, False), False, False, None),
        ((True, False), None, True, None),
    ],
)
def test_answerability_and_reference_selection(
    labels,
    expected_majority,
    expected_disagreement,
    expected_ragas_reference,
):
    qa = make_qa([make_answer() if label else make_unanswerable() for label in labels])

    result = build_question_references(qa)

    assert result.majority_answerable is expected_majority
    assert result.has_answerability_disagreement is expected_disagreement
    assert result.ragas_reference == expected_ragas_reference


def test_ragas_reference_uses_first_answerable_annotation():
    qa = make_qa(
        [
            make_unanswerable(),
            make_answer("First answer"),
            make_answer("Second answer"),
        ]
    )

    result = build_question_references(qa)

    assert result.ragas_reference == "First answer"


def test_keeps_evidence_separate_by_annotator():
    qa = make_qa(
        [
            AnswerAnnotation(
                free_form_answer="Adam",
                evidence=["Paragraph A"],
            ),
            AnswerAnnotation(
                free_form_answer="Adam",
                evidence=["Paragraph B"],
            ),
        ]
    )

    result = build_question_references(qa)

    assert result.references[0].evidence == ("Paragraph A",)
    assert result.references[1].evidence == ("Paragraph B",)


def test_rejects_question_without_annotations():
    with pytest.raises(ValueError, match="no answer annotations"):
        build_question_references(make_qa([]))


def test_build_reference_index():
    examples = [
        make_qa([make_answer()], paper_id="paper-1"),
        make_qa([make_answer()], paper_id="paper-2"),
    ]

    index = build_reference_index(examples)

    assert len(index) == 2
    assert index[("paper-1", "question-1")].answers == ("Adam",)
    assert index[("paper-2", "question-1")].answers == ("Adam",)


def test_rejects_duplicate_question_keys():
    qa = make_qa([make_answer()])

    with pytest.raises(ValueError, match="Duplicate question key"):
        build_reference_index([qa, qa])


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("BIBREF19, BIBREF20", False),
        ("TABREF12", False),
        ("FIGREF1, TABREF2", False),
        ("multilingual NMT (MNMT) BIBREF19", True),
        ("Adam optimizer", True),
        ("0.0001", True),
        ("yes", True),
        ("", False),
        ("   ", False),
    ],
)
def test_has_semantic_content(answer, expected):
    assert has_semantic_content(answer) is expected


def test_ragas_reference_skips_marker_only_answers():
    qa = make_qa(
        [
            make_answer("BIBREF19, BIBREF20"),
            make_answer("multilingual NMT (MNMT) BIBREF19"),
        ]
    )

    result = build_question_references(qa)

    assert result.ragas_reference == ("multilingual NMT (MNMT) BIBREF19")

    assert result.answers == (
        "BIBREF19, BIBREF20",
        "multilingual NMT (MNMT) BIBREF19",
    )


def test_ragas_reference_returns_none_for_marker_only_answers():
    qa = make_qa(
        [
            make_answer("BIBREF19"),
            make_answer("TABREF12"),
        ]
    )

    result = build_question_references(qa)

    assert result.majority_answerable is True
    assert result.ragas_reference is None
    assert result.annotation_count == 2
