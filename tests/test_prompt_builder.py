from dataclasses import replace

import pytest

from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.prompt_builder import (
    SYSTEM_PROMPT,
    prepare_prompt,
)
from paper_rag.retrieval.bm25_retriever import BM25RetrievalResult
from paper_rag.schemas import SentenceTokenChunk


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
        token_count=99,
        sentence_count=1,
    )

    return BM25RetrievalResult(
        rank=rank,
        score=1.0 / rank,
        chunk=chunk,
    )


def test_messages_and_citation_mapping():
    ranked = [
        make_ranked(1, "Adam"),
        make_ranked(2, "SGD"),
    ]

    result = prepare_prompt(
        "Which optimizer?",
        ranked,
        count_words,
        ContextBudget(),
    )

    assert [message["role"] for message in result.messages] == [
        "system",
        "user",
    ]

    assert result.messages[0]["content"] == SYSTEM_PROMPT

    assert "Which optimizer?" in result.messages[1]["content"]

    assert result.packed_context.text in result.messages[1]["content"]

    assert result.packed_context.citation_map["E2"].chunk == ranked[1].chunk

    assert result.estimated_total_tokens <= result.request_token_limit


@pytest.mark.parametrize(
    ("question", "other_caption", "asked_caption"),
    [
        (
            "表 2(a) 的 Dev 行 REFUTES 列是多少？",
            "Table 20: Other.",
            "Table 2: Results.",
        ),
        (
            "附录表 2 的 Dev 行 REFUTES 列是多少？",
            "Table 2: Other.",
            "Appendix Table 2: Results.",
        ),
    ],
)
def test_context_prefers_structured_rows_from_the_table_named_in_the_question(
    question, other_caption, asked_caption
):
    plain = make_ranked(1, "Table 2. Dev 112 64.")
    other_table = make_ranked(2, f"{other_caption}\nFold: Dev | REFUTES: 200")
    asked_table = make_ranked(3, f"{asked_caption}\nFold: Dev | REFUTES: 64")
    ranked = [
        plain,
        replace(
            other_table, chunk=other_table.chunk.model_copy(update={"kind": "table"})
        ),
        replace(
            asked_table, chunk=asked_table.chunk.model_copy(update={"kind": "table"})
        ),
    ]
    result = prepare_prompt(
        question,
        ranked,
        count_words,
        ContextBudget(),
        cited_claims=True,
    )

    assert result.packed_context.citation_map["E1"].chunk == ranked[2].chunk
    assert result.packed_context.citation_map["E2"].chunk == plain.chunk


def test_ocr_table_prompt_keeps_citations_when_one_column_is_requested():
    hit = make_ranked(1, "Table 2: Metrics\nInput: Full text | Overall / Test: 32.80")
    hit = replace(
        hit, chunk=hit.chunk.model_copy(update={"kind": "table", "ocr": True})
    )
    result = prepare_prompt(
        "表 2 的 Full text 行，Overall 的 Test 列是什么？请只给该列。",
        [hit],
        count_words,
        ContextBudget(),
        cited_claims=True,
    )

    instruction = str(result.messages[-1]["content"]).split("Retrieved evidence:")[1]
    assert (
        "citations are required even if the question requests only one value"
        in instruction
    )
    assert "complete Simplified Chinese sentence" in instruction


def test_empty_retrieval():
    result = prepare_prompt(
        "Which optimizer?",
        [],
        count_words,
        ContextBudget(),
    )

    assert result.packed_context.selected == ()
    assert '"answer": "unanswerable"' in SYSTEM_PROMPT


@pytest.mark.parametrize("question", ["", "  \n"])
def test_rejects_blank_question(question):
    with pytest.raises(ValueError, match="Question must not be empty"):
        prepare_prompt(
            question,
            [],
            count_words,
            ContextBudget(),
        )


@pytest.mark.parametrize("overhead", [-1, True, 1.5])
def test_rejects_invalid_overhead(overhead):
    with pytest.raises(ValueError, match="Message overhead"):
        prepare_prompt(
            "Question?",
            [],
            count_words,
            ContextBudget(),
            overhead,
        )


def test_long_question_reduces_evidence_budget():
    question = "word " * 300

    baseline = prepare_prompt(
        question,
        [],
        count_words,
        ContextBudget(),
        0,
    )

    budget = ContextBudget(
        target_context_tokens=100,
        request_token_limit=baseline.estimated_prompt_tokens + 8 + 1,
        prompt_reserve_tokens=1,
        max_completion_tokens=1,
    )

    ranked = [
        make_ranked(1, "Adam"),
        make_ranked(2, "SGD"),
    ]

    result = prepare_prompt(
        question,
        ranked,
        count_words,
        budget,
        0,
    )

    assert result.packed_context.budget == 8
    assert result.packed_context.token_count == 8
    assert result.estimated_total_tokens == budget.request_token_limit


def test_repack_after_message_boundary_overflow():
    def boundary_counter(text: str) -> int:
        return count_words(text) + int("Question:" in text and "[E2]" in text)

    question = "Which optimizer?"

    baseline = prepare_prompt(
        question,
        [],
        boundary_counter,
        ContextBudget(),
        0,
    )

    budget = ContextBudget(
        target_context_tokens=8,
        request_token_limit=baseline.estimated_prompt_tokens + 8 + 1,
        prompt_reserve_tokens=1,
        max_completion_tokens=1,
    )

    ranked = [
        make_ranked(1, "Adam"),
        make_ranked(2, "SGD"),
    ]

    result = prepare_prompt(
        question,
        ranked,
        boundary_counter,
        budget,
        0,
    )

    assert result.packed_context.budget == 7

    assert list(result.packed_context.citation_map) == ["E1"]

    assert "[E2]" not in result.messages[1]["content"]

    assert result.estimated_total_tokens <= budget.request_token_limit


def test_fixed_prompt_too_large():
    budget = ContextBudget(
        target_context_tokens=8,
        request_token_limit=10,
        prompt_reserve_tokens=1,
        max_completion_tokens=1,
    )

    with pytest.raises(ValueError, match="No token budget remains"):
        prepare_prompt(
            "Question?",
            [],
            count_words,
            budget,
            0,
        )
