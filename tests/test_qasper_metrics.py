import pytest

from paper_rag.evaluation.evidence_metrics import (
    evaluate_evidence,
    paragraph_scores,
    project_cited_paragraphs,
)
from paper_rag.evaluation.qasper_metrics import (
    exact_match,
    normalize_answer,
    score_answer,
    score_answerability,
    token_f1,
)
from paper_rag.evaluation.qasper_reference import (
    build_question_references,
)
from paper_rag.schemas import (
    AnswerAnnotation,
    ChunkSpan,
    PaperDocument,
    PaperParagraph,
    PaperSection,
    QAExample,
    SentenceTokenChunk,
)


def make_references(
    answers: list[AnswerAnnotation],
):
    qa = QAExample(
        question_id="q1",
        paper_id="p1",
        question="Which optimizer was used?",
        split="validation",
        answers=answers,
    )

    return build_question_references(qa)


@pytest.fixture
def paper():
    return PaperDocument(
        paper_id="p1",
        title="Test paper",
        abstract="Abstract evidence.",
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
                        text="The learning rate is 0.01.",
                    ),
                ],
            ),
            PaperSection(
                section_index=1,
                section_name="Results",
                paragraphs=[
                    PaperParagraph(
                        paragraph_index=0,
                        text="The model performs well.",
                    ),
                ],
            ),
        ],
    )


def make_chunk(
    chunk_id="c1",
    section_index=0,
    paragraph_index=0,
    text="The model uses Adam.",
    paper_id="p1",
):
    return SentenceTokenChunk(
        chunk_id=chunk_id,
        paper_id=paper_id,
        split="validation",
        section_index=section_index,
        section_name="Test section",
        text=text,
        token_count=5,
        sentence_count=1,
        spans=[
            ChunkSpan(
                paragraph_index=paragraph_index,
                start_char=0,
                end_char=len(text),
                chunk_start=0,
                chunk_end=len(text),
            ),
        ],
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The Adam optimizer.", "adam optimizer"),
        ("  An   Example! ", "example"),
        ("Adam-based", "adambased"),
        ("BIBREF19", "bibref19"),
        ("0.0001", "00001"),
    ],
)
def test_normalize_answer(text, expected):
    assert normalize_answer(text) == expected


@pytest.mark.parametrize(
    ("prediction", "reference", "expected"),
    [
        ("Adam", "Adam", 1.0),
        ("Adam optimizer", "Adam", 2 / 3),
        ("Adam", "SGD", 0.0),
        ("model model model", "model model", 0.8),
        ("unanswerable", "unanswerable", 1.0),
        ("", "", 0.0),
        ("", "Adam", 0.0),
    ],
)
def test_token_f1(prediction, reference, expected):
    assert token_f1(
        prediction,
        reference,
    ) == pytest.approx(expected)


def test_exact_match():
    assert exact_match("The Adam optimizer.", "adam optimizer") == 1.0
    assert exact_match("Adam optimizer", "Adam") == 0.0
    assert exact_match("Adam SGD", "SGD Adam") == 0.0


def test_answer_scores_use_best_reference():
    references = make_references(
        [
            AnswerAnnotation(free_form_answer="Adam"),
            AnswerAnnotation(
                extractive_spans=["Adam optimizer"],
            ),
            AnswerAnnotation(free_form_answer="SGD"),
        ]
    )

    result = score_answer("Adam optimizer", references)

    assert result.f1 == 1.0
    assert result.exact_match == 1.0
    assert result.best_reference_index == 1
    assert result.best_reference_type == "extractive"


def test_answer_f1_and_majority_can_disagree():
    references = make_references(
        [
            AnswerAnnotation(unanswerable=True),
            AnswerAnnotation(unanswerable=True),
            AnswerAnnotation(free_form_answer="Adam"),
        ]
    )

    result = score_answer("Adam", references)

    assert result.f1 == 1.0
    assert references.majority_answerable is False


def test_answerability_confusion_matrix():
    result = score_answerability(
        [
            (False, False),
            (False, True),
            (True, False),
            (True, True),
            (None, True),
        ]
    )

    assert result.true_positives == 1
    assert result.false_positives == 1
    assert result.true_negatives == 1
    assert result.false_negatives == 1

    assert result.total_count == 5
    assert result.evaluated_count == 4
    assert result.excluded_count == 1

    assert result.accuracy == 0.5
    assert result.precision == 0.5
    assert result.recall == 0.5
    assert result.f1 == 0.5


def test_answerability_without_eligible_labels():
    result = score_answerability([(None, True), (None, False)])

    assert result.evaluated_count == 0
    assert result.accuracy is None
    assert result.f1 is None


def test_project_partial_paragraph(paper):
    chunk = make_chunk(text="The model")

    result = project_cited_paragraphs(
        paper,
        [chunk],
    )

    assert result == ("The model uses Adam.",)


def test_project_deduplicates_overlapping_chunks(paper):
    chunks = [
        make_chunk(chunk_id="c1"),
        make_chunk(chunk_id="c2"),
    ]

    result = project_cited_paragraphs(paper, chunks)

    assert result == ("The model uses Adam.",)


def test_project_uses_section_and_paragraph_indices(paper):
    chunks = [
        make_chunk(),
        make_chunk(
            chunk_id="c2",
            section_index=1,
            paragraph_index=0,
            text="The model performs well.",
        ),
    ]

    result = project_cited_paragraphs(paper, chunks)

    assert result == (
        "The model uses Adam.",
        "The model performs well.",
    )


def test_rejects_chunk_from_another_paper(paper):
    chunk = make_chunk(paper_id="other-paper")

    with pytest.raises(ValueError, match="another paper"):
        project_cited_paragraphs(paper, [chunk])


def test_rejects_chunk_without_spans(paper):
    chunk = make_chunk()
    chunk.spans = []

    with pytest.raises(ValueError, match="no source spans"):
        project_cited_paragraphs(paper, [chunk])


@pytest.mark.parametrize(
    ("prediction", "reference", "expected"),
    [
        (["A", "B"], ["B", "C"], 0.5),
        (["A"], ["A"], 1.0),
        ([], [], 1.0),
        ([], ["A"], 0.0),
        (["A"], [], 0.0),
    ],
)
def test_paragraph_f1(prediction, reference, expected):
    result = paragraph_scores(prediction, reference)

    assert result.f1 == pytest.approx(expected)


def test_body_and_text_evidence_scores_differ(paper):
    references = make_references(
        [
            AnswerAnnotation(
                free_form_answer="Adam",
                evidence=[
                    "The model uses Adam.",
                    "Abstract evidence.",
                    "FLOAT SELECTED: Table 1",
                ],
            ),
        ]
    )

    result = evaluate_evidence(
        paper,
        [make_chunk()],
        references,
    )

    assert result.text.precision == 1.0
    assert result.text.recall == 0.5
    assert result.text.f1 == pytest.approx(2 / 3)

    assert result.body is not None
    assert result.body.f1 == 1.0
    assert result.body_reference_count == 1
    assert result.unmatched_text_evidence_count == 1


def test_evidence_uses_best_reference(paper):
    references = make_references(
        [
            AnswerAnnotation(
                free_form_answer="Adam",
                evidence=["The learning rate is 0.01."],
            ),
            AnswerAnnotation(
                free_form_answer="Adam",
                evidence=["The model uses Adam."],
            ),
        ]
    )

    result = evaluate_evidence(
        paper,
        [make_chunk()],
        references,
    )

    assert result.text.f1 == 1.0
    assert result.text.best_reference_index == 1


def test_body_score_is_none_without_body_evidence(paper):
    references = make_references(
        [
            AnswerAnnotation(
                free_form_answer="Adam",
                evidence=["Abstract evidence."],
            ),
        ]
    )

    result = evaluate_evidence(
        paper,
        [],
        references,
    )

    assert result.text.f1 == 0.0
    assert result.body is None
    assert result.body_reference_count == 0


def test_unanswerable_with_empty_citations(paper):
    references = make_references([AnswerAnnotation(unanswerable=True)])

    result = evaluate_evidence(
        paper,
        [],
        references,
    )

    assert result.text.f1 == 1.0
    assert result.body is None
