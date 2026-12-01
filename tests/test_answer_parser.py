import pytest

from paper_rag.generation.answer_parser import AnswerValidationError, parse_answer
from paper_rag.generation.context_packer import ContextBudget, pack_context
from paper_rag.retrieval.bm25_retriever import BM25RetrievalResult
from paper_rag.schemas import ChunkSpan, SentenceTokenChunk


def count_words(text: str) -> int:
    return len(text.split())


def make_ranked(rank: int, text: str) -> BM25RetrievalResult:
    chunk = SentenceTokenChunk(
        chunk_id=f"c{rank}",
        paper_id="paper-1",
        split="validation",
        section_index=0,
        section_name="Methods",
        text=text,
        spans=[
            ChunkSpan(
                paragraph_index=rank - 1,
                start_char=0,
                end_char=len(text),
                chunk_start=0,
                chunk_end=len(text),
            )
        ],
        token_count=99,
        sentence_count=1,
    )
    return BM25RetrievalResult(rank=rank, score=1.0 / rank, chunk=chunk)


@pytest.fixture
def packed_context():
    return pack_context(
        [
            make_ranked(1, "Adam"),
            make_ranked(2, "SGD"),
            make_ranked(3, "Not selected evidence"),
        ],
        count_words,
        ContextBudget(target_context_tokens=8),
    )


def test_resolves_citations_in_model_order(packed_context):
    result = parse_answer(
        {
            "answer": "SGD and Adam",
            "answerable": True,
            "citations": ["E2", "E1"],
        },
        packed_context,
    )

    assert result.answer == "SGD and Adam"
    assert result.answerable is True
    assert result.citation_ids == ("E2", "E1")
    assert result.citations[0].chunk.chunk_id == "c2"
    assert result.citations[0].chunk.section_name == "Methods"
    assert result.citations[0].retrieval_rank == 2
    assert result.citations[0].chunk.spans[0].paragraph_index == 1


@pytest.mark.parametrize("with_evidence", [True, False])
def test_valid_abstention(packed_context, with_evidence):
    context = (
        packed_context
        if with_evidence
        else pack_context([], count_words, ContextBudget())
    )
    result = parse_answer(
        {
            "answer": "unanswerable",
            "answerable": False,
            "citations": [],
        },
        context,
    )

    assert result.answer == "unanswerable"
    assert result.answerable is False
    assert result.citations == ()
    assert result.citation_ids == ()


@pytest.mark.parametrize(
    "overrides",
    [
        {"answer": 123},
        {"answer": "   "},
        {"answer": "unanswerable"},
        {"answerable": "true"},
        {"answerable": 1},
        {"answerable": None},
        {"citations": "E1"},
        {"citations": [1]},
        {"citations": None},
        {"citations": []},
        {"citations": ["E1", "E1"]},
        {"answerable": False, "citations": []},
        {"answer": "unanswerable", "answerable": False},
        {"reasoning": "Extra field"},
    ],
)
def test_rejects_invalid_payload(packed_context, overrides):
    data = {
        "answer": "Adam",
        "answerable": True,
        "citations": ["E1"],
    }
    data.update(overrides)

    with pytest.raises(AnswerValidationError, match="Invalid answer payload"):
        parse_answer(data, packed_context)


@pytest.mark.parametrize("field", ["answer", "answerable", "citations"])
def test_rejects_missing_fields(packed_context, field):
    data = {
        "answer": "Adam",
        "answerable": True,
        "citations": ["E1"],
    }
    del data[field]

    with pytest.raises(AnswerValidationError, match="Invalid answer payload"):
        parse_answer(data, packed_context)


@pytest.mark.parametrize("evidence_id", ["E99", "E3", "[E1]", " E1", ""])
def test_rejects_unknown_citations(packed_context, evidence_id):
    assert packed_context.candidate_count == 3
    assert list(packed_context.citation_map) == ["E1", "E2"]

    with pytest.raises(AnswerValidationError, match="Unknown evidence ID"):
        parse_answer(
            {
                "answer": "Adam",
                "answerable": True,
                "citations": ["E1", evidence_id],
            },
            packed_context,
        )


def test_cannot_cite_empty_context():
    context = pack_context([], count_words, ContextBudget())

    with pytest.raises(AnswerValidationError, match="Unknown evidence ID"):
        parse_answer(
            {
                "answer": "Adam",
                "answerable": True,
                "citations": ["E1"],
            },
            context,
        )
