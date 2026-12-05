from dataclasses import replace

import pytest

from paper_rag.generation.answer_parser import (
    AnswerValidationError,
    NumericEvidenceError,
    parse_answer,
    parse_claims,
)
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


def test_claims_generate_an_answer_and_include_verified_quotes(packed_context):
    result = parse_claims(
        {
            "claims": [
                {
                    "text": "首个优化器是 Adam。",
                    "citations": [{"evidence_id": "E1", "quote": "Adam"}],
                },
                {
                    "text": "第二个优化器是 SGD。",
                    "citations": [{"evidence_id": "E2", "quote": "SGD"}],
                },
            ]
        },
        packed_context,
    )
    assert result.answer == "首个优化器是 Adam。\n第二个优化器是 SGD。"
    assert result.citation_ids == ("E1", "E2")
    assert [claim.citations[0].quote for claim in result.claims] == ["Adam", "SGD"]


@pytest.mark.parametrize(
    ("citations", "message"),
    [
        ([], "Invalid claims payload"),
        ([{"evidence_id": "E3", "quote": "Adam"}], "Unknown evidence ID"),
        ([{"evidence_id": "E1", "quote": "Adam"}] * 2, "repeated an evidence ID"),
    ],
)
def test_claims_reject_invalid_references(packed_context, citations, message):
    with pytest.raises(AnswerValidationError, match=message):
        parse_claims(
            {"claims": [{"text": "Adam", "citations": citations}]}, packed_context
        )


@pytest.mark.parametrize("citation", ["E1", {"evidence_id": "E1", "quote": "SGD"}])
def test_full_original_block_is_used_when_no_exact_quote_is_available(
    packed_context, citation
):
    result = parse_claims(
        {"claims": [{"text": "使用 Adam。", "citations": [citation]}]}, packed_context
    )
    excerpt = result.claims[0].citations[0]
    assert excerpt.quote == "Adam"
    assert excerpt.precise is False


def test_legacy_answer_keeps_resolved_sources_without_claims(packed_context):
    result = parse_claims(
        {"answer": "Adam", "answerable": True, "citations": ["E1"]}, packed_context
    )
    assert result.citation_ids == ("E1",)
    assert result.claims == ()


@pytest.mark.parametrize(
    ("given", "claimed", "supported"),
    [
        ("The dataset contains 1,409 claims.", "论文报告 １４０９ 条。", True),
        ("The dataset contains 1.4K claims.", "论文报告 1409 条。", False),
        ("The rate was 16 percent.", "比率为16%。", True),
        ("The group had 16 people.", "比率为16%。", False),
        ("The estimate was −2.5.", "估计值是 2.5。", False),
        ("Each participant received $12.", "每位参与者获得 12 美元。", True),
        ("Each participant received 8 US dollars.", "报酬为 $8。", True),
        ("The adjustment was -USD 4.50.", "调整金额为 −4.50 美元。", True),
        ("The grant was US$2.5K.", "资助金额为 2.5K 美元。", True),
        ("Fig. 4 shows participants receiving $12.", "差额是 4 美元。", False),
    ],
)
def test_claims_require_numbers_that_appear_in_cited_evidence(
    given, claimed, supported
):
    context = pack_context([make_ranked(1, given)], count_words, ContextBudget())
    payload = {"claims": [{"text": claimed, "citations": ["E1"]}]}

    if supported:
        assert parse_claims(payload, context).answer == claimed
    else:
        with pytest.raises(NumericEvidenceError):
            parse_claims(payload, context)


def test_uses_the_cited_paragraph_if_short_quote_omits_the_number():
    source = "The dataset contains 1,409 claims. We report test accuracy."
    context = pack_context([make_ranked(1, source)], count_words, ContextBudget())
    result = parse_claims(
        {
            "claims": [
                {
                    "text": "共 1409 条。",
                    "citations": [
                        {"evidence_id": "E1", "quote": "We report test accuracy."}
                    ],
                }
            ]
        },
        context,
    )
    assert result.claims[0].citations[0].quote == source
    assert not result.claims[0].citations[0].precise


@pytest.mark.parametrize(
    ("claim", "supported"),
    [
        ("表4报告的开发集数量是112。", True),
        ("开发集数量是4。", False),
        ("开发集数量是2025。", False),
    ],
)
def test_table_number_and_column_label_cannot_support_a_cell_value(claim, supported):
    row = "Table 4: Results.\nSplit: Dev | 2025: 112"
    ranking = make_ranked(1, row)
    table = replace(ranking, chunk=ranking.chunk.model_copy(update={"kind": "table"}))
    context = pack_context([table], count_words, ContextBudget())
    payload = {
        "claims": [
            {"text": claim, "citations": [{"evidence_id": "E1", "quote": "112"}]}
        ]
    }

    if supported:
        result = parse_claims(payload, context)
        assert result.claims[0].citations[0].quote == row
    else:
        with pytest.raises(NumericEvidenceError):
            parse_claims(payload, context)
