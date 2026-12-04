from unittest.mock import Mock

import pytest

from paper_rag.generation.context_packer import ContextBudget, pack_context
from paper_rag.retrieval.bm25_retriever import BM25RetrievalResult
from paper_rag.schemas import ChunkSpan, SentenceTokenChunk


def make_ranked(
    rank: int,
    text: str,
    chunk_id: str | None = None,
    paper_id: str = "paper-1",
) -> BM25RetrievalResult:
    chunk = SentenceTokenChunk(
        chunk_id=chunk_id or f"c{rank}",
        paper_id=paper_id,
        split="validation",
        section_index=0,
        section_name="Introduction",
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


def count_words(text: str) -> int:
    return len(text.split())


def small_budget(limit: int) -> ContextBudget:
    return ContextBudget(
        target_context_tokens=limit,
        request_token_limit=limit + 2,
        prompt_reserve_tokens=1,
        max_completion_tokens=1,
    )


def test_default_budget():
    assert ContextBudget().effective_context_tokens == 2048


def test_request_limit_reduces_context_budget():
    budget = ContextBudget(
        target_context_tokens=2048,
        request_token_limit=3072,
        prompt_reserve_tokens=512,
        max_completion_tokens=1536,
    )
    assert budget.effective_context_tokens == 1024


@pytest.mark.parametrize(
    "overrides",
    [
        {"target_context_tokens": 0},
        {"request_token_limit": 2048},
        {"prompt_reserve_tokens": -1},
        {"max_completion_tokens": 0},
        {"request_token_limit": True},
    ],
)
def test_invalid_budget(overrides):
    with pytest.raises(ValueError):
        ContextBudget(**overrides)


def test_pack_preserves_text_rank_and_citations():
    ranked = [
        make_ranked(1, "first"),
        make_ranked(2, "too many words"),
        make_ranked(3, "third"),
    ]

    packed = pack_context(ranked, count_words, small_budget(8))

    assert [block.retrieval_rank for block in packed.selected] == [1, 3]
    assert list(packed.citation_map) == ["E1", "E2"]
    assert packed.citation_map["E2"].chunk == ranked[2].chunk
    assert packed.text == (
        "[E1] Section: Introduction\nfirst\n\n[E2] Section: Introduction\nthird"
    )
    assert packed.token_count == 8
    assert packed.skipped_candidates == 1
    assert packed.oversized_candidates == 0


def test_oversized_chunk_is_not_truncated():
    ranked = [make_ranked(1, "one two three"), make_ranked(2, "small")]
    packed = pack_context(ranked, count_words, small_budget(4))

    assert packed.selected[0].chunk.text == "small"
    assert packed.selected[0].retrieval_rank == 2
    assert packed.selected[0].evidence_id == "E1"
    assert packed.oversized_candidates == 1
    assert packed.skipped_candidates == 1
    assert packed.token_count == 4


def test_combined_text_is_recounted():
    def boundary_counter(text: str) -> int:
        extra = int("\n\n" in text and "second" in text)
        return count_words(text) + extra

    ranked = [
        make_ranked(1, "first"),
        make_ranked(2, "second"),
        make_ranked(3, "third"),
    ]

    packed = pack_context(ranked, boundary_counter, small_budget(8))

    assert [block.retrieval_rank for block in packed.selected] == [1, 3]
    assert packed.token_count == boundary_counter(packed.text) == 8


def test_empty_ranking():
    packed = pack_context([], count_words, small_budget(8))

    assert packed.selected == ()
    assert packed.text == ""
    assert packed.token_count == 0
    assert packed.citation_map == {}
    assert packed.skipped_candidates == 0


def test_no_chunk_fits():
    packed = pack_context(
        [make_ranked(1, "one two three")],
        count_words,
        small_budget(2),
    )

    assert packed.selected == ()
    assert packed.token_count == 0
    assert packed.skipped_candidates == 1
    assert packed.oversized_candidates == 1


def test_rejects_duplicate_chunk_id():
    ranked = [make_ranked(1, "first", "c1"), make_ranked(2, "second", "c1")]

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        pack_context(ranked, count_words, small_budget(8))


def test_rejects_mixed_papers():
    ranked = [make_ranked(1, "first"), make_ranked(2, "second", paper_id="p2")]

    with pytest.raises(ValueError, match="same paper and split"):
        pack_context(ranked, count_words, small_budget(8))


def test_rejects_unordered_ranks():
    with pytest.raises(ValueError, match="consecutive and ordered"):
        pack_context([make_ranked(2, "second")], count_words, small_budget(8))


def test_rejects_empty_chunk_text():
    with pytest.raises(ValueError, match="must not be empty"):
        pack_context([make_ranked(1, "   ")], count_words, small_budget(8))


def test_tokenizer_uses_gpt_oss_encoding(monkeypatch):
    from paper_rag.generation import token_counter

    encoding = Mock()
    encoding.encode_ordinary.return_value = [1, 2, 3]
    get_encoding = Mock(return_value=encoding)
    monkeypatch.setattr(token_counter.tiktoken, "get_encoding", get_encoding)

    counter = token_counter.GPTOSSTokenCounter("openai/gpt-oss-120b")

    assert counter.count("some text") == 3
    get_encoding.assert_called_once_with("o200k_harmony")
    encoding.encode_ordinary.assert_called_once_with("some text")


def test_tokenizer_rejects_unsupported_model(monkeypatch):
    from paper_rag.generation import token_counter

    get_encoding = Mock()
    monkeypatch.setattr(token_counter.tiktoken, "get_encoding", get_encoding)

    with pytest.raises(ValueError, match="Unsupported GPT-OSS model"):
        token_counter.GPTOSSTokenCounter("different-model")

    get_encoding.assert_not_called()


def test_prompt_token_counter_estimates_for_non_gpt_oss(monkeypatch):
    from paper_rag.generation import token_counter

    encoding = Mock()
    encoding.encode_ordinary.return_value = [1, 2]
    get_encoding = Mock(return_value=encoding)
    monkeypatch.setattr(token_counter.tiktoken, "get_encoding", get_encoding)

    counter = token_counter.PromptTokenCounter(
        "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    )

    assert counter.count("研究方法") == 2
    get_encoding.assert_called_once_with("o200k_base")
