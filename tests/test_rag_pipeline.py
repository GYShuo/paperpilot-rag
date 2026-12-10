from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from paper_rag.generation.answer_parser import AnswerValidationError
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.llm_client import GenerationResult, LLMGenerationError
from paper_rag.pipeline.paper_comparison import compare_papers
from paper_rag.pipeline.rag_pipeline import RAGPipeline
from paper_rag.pipeline.study_evidence import measured_results, study_limitations
from paper_rag.retrieval.bm25_retriever import BM25RetrievalResult, BM25Retriever
from paper_rag.retrieval.hybrid_retriever import HybridRetriever
from paper_rag.retrieval.paper_retriever import PaperRetriever
from paper_rag.retrieval.reranker import (
    RerankedRetrievalResult,
    RerankerUnavailableError,
)
from paper_rag.retrieval.windowed_dense_retriever import WindowedDenseRetriever
from paper_rag.schemas import EmbeddingWindow, SentenceTokenChunk


def make_chunk(
    chunk_id: str,
    paper_id: str,
    text: str,
) -> SentenceTokenChunk:
    return SentenceTokenChunk(
        chunk_id=chunk_id,
        paper_id=paper_id,
        split="validation",
        section_index=0,
        section_name="Methods",
        text=text,
        token_count=3,
        sentence_count=1,
    )


def make_window(
    chunk: SentenceTokenChunk,
    index: int,
    start: int,
    end: int,
) -> EmbeddingWindow:
    return EmbeddingWindow(
        window_id=f"{chunk.chunk_id}-w{index}",
        parent_chunk_id=chunk.chunk_id,
        paper_id=chunk.paper_id,
        split=chunk.split,
        section_index=chunk.section_index,
        section_name=chunk.section_name,
        window_index=index,
        text=chunk.text[start:end],
        start_char=start,
        end_char=end,
        token_start=index,
        token_end=index + 1,
        token_count=3,
    )


@pytest.fixture
def index_data():
    first = make_chunk("c1", "p1", "alpha beta")
    second = make_chunk("c2", "p1", "Adam")
    third = make_chunk("c3", "p2", "Adam")

    chunks = [first, second, third]

    windows = [
        make_window(first, 0, 0, 5),
        make_window(first, 1, 6, 10),
        make_window(second, 0, 0, 4),
        make_window(third, 0, 0, 4),
    ]

    embeddings = np.asarray(
        [
            [0.0, 1.0],
            [1.0, 0.0],
            [0.6, 0.8],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )

    return chunks, windows, embeddings


@pytest.fixture
def query_encoder():
    return Mock(
        return_value=np.asarray([1.0, 0.0], dtype=np.float32),
    )


@pytest.fixture
def retriever(index_data, query_encoder):
    chunks, windows, embeddings = index_data

    return PaperRetriever(
        chunks=chunks,
        windows=windows,
        embeddings=embeddings,
        encode_query=query_encoder,
    )


@pytest.fixture
def llm_client():
    client = Mock()

    client.config = SimpleNamespace(
        max_completion_tokens=1536,
    )

    client.generate_json.return_value = make_generation(
        {
            "answer": "Adam",
            "answerable": True,
            "citations": ["E1"],
        }
    )

    return client


def make_generation(data):
    return GenerationResult(
        model="test-model",
        raw_text="mock response",
        data=data,
        prompt_tokens=300,
        completion_tokens=20,
        total_tokens=320,
        latency_seconds=0.1,
        finish_reason="stop",
    )


def count_words(text: str) -> int:
    return len(text.split())


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_general_question_ranking_ignores_subtables_but_table_queries_find_them(
    index_data, query_encoder, llm_client, mode
):
    chunks, windows, embeddings = index_data
    panel = make_chunk(
        "panel", "p1", "Table 1: Methods.\nSubtable 2\nMethod: Adam | %: 24.2%"
    ).model_copy(update={"kind": "table"})
    added = PaperRetriever(
        chunks=[*chunks, panel],
        windows=[*windows, make_window(panel, 0, 0, len(panel.text))],
        embeddings=np.vstack([embeddings, [1.0, 0.0]]),
        encode_query=query_encoder,
    )
    previous = PaperRetriever(chunks, windows, embeddings, query_encoder)
    pipeline = RAGPipeline(added, llm_client, count_words)

    general = pipeline.answer("p1", "Adam", mode=mode)
    assert general.ranked_results == previous.retrieve("p1", "Adam", mode=mode)

    specific = pipeline.answer("p1", "Adam in Table 1", mode=mode)
    assert any(hit.chunk.chunk_id == "panel" for hit in specific.ranked_results)


def test_dense_ranks_best_window_and_filters_paper(
    retriever,
    query_encoder,
):
    results = retriever.retrieve("p1", "Adam", mode="dense")

    assert [item.chunk.chunk_id for item in results] == ["c1", "c2"]
    assert [item.rank for item in results] == [1, 2]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.6)
    assert results[0].matched_window.window_id == "c1-w1"

    query_encoder.assert_called_once_with("Adam")


def test_bm25_preserves_global_corpus_statistics(
    retriever,
    index_data,
    query_encoder,
):
    chunks, _, _ = index_data

    baseline = BM25Retriever()
    baseline.build_index(chunks)

    expected = baseline.search("Adam", paper_id="p1")
    results = retriever.retrieve("p1", "Adam", mode="bm25")

    assert results == tuple(expected)
    assert [item.chunk.chunk_id for item in results] == ["c2"]

    query_encoder.assert_not_called()


def test_hybrid_fuses_complete_rankings(retriever):
    results = retriever.retrieve("p1", "Adam", mode="hybrid")

    assert [item.chunk.chunk_id for item in results] == ["c2", "c1"]
    assert results[0].dense_rank == 2
    assert results[0].bm25_rank == 1
    assert results[1].bm25_rank is None

    expected_score = 1.0 / 62 + 1.0 / 61

    assert results[0].score == pytest.approx(expected_score)


def test_bm25_no_matching_candidates(retriever, query_encoder):
    results = retriever.retrieve(
        "p1",
        "unknownterm",
        mode="bm25",
    )

    assert results == ()
    query_encoder.assert_not_called()


def test_unknown_paper(retriever, query_encoder):
    with pytest.raises(ValueError, match="Paper not found"):
        retriever.retrieve("missing-paper", "Adam")

    query_encoder.assert_not_called()


def test_invalid_retrieval_mode(retriever):
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        retriever.retrieve("p1", "Adam", mode="invalid")


def test_load_from_store_without_document_encoding(index_data):
    chunks, windows, embeddings = index_data

    store = Mock()

    store.load.return_value = (
        chunks,
        windows,
        embeddings,
        {
            "embedding_dimension": 2,
            "max_sequence_length": 256,
        },
    )

    embedder = Mock()
    embedder.model_name = "test-embedding-model"
    embedder.dimension = 2
    embedder.max_seq_length = 256
    embedder.encode_query.return_value = np.asarray(
        [1.0, 0.0],
        dtype=np.float32,
    )

    retriever = PaperRetriever.from_store(
        store,
        embedder,
        show_progress_bar=False,
    )

    store.load.assert_called_once_with(
        expected_model_name="test-embedding-model",
        show_progress_bar=False,
    )

    embedder.encode_windows.assert_not_called()
    embedder.encode_documents.assert_not_called()
    embedder.encode_query.assert_not_called()

    assert retriever.paper_ids == frozenset({"p1", "p2"})

    retriever.retrieve("p1", "Adam", mode="dense")

    embedder.encode_query.assert_called_once_with("Adam")


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_pipeline_integrates_all_retrieval_modes(
    retriever,
    llm_client,
    mode,
):
    pipeline = RAGPipeline(
        retriever=retriever,
        llm_client=llm_client,
        count_tokens=count_words,
    )

    result = pipeline.answer("p1", "Adam", mode=mode)

    assert result.paper_id == "p1"
    assert result.question == "Adam"
    assert result.retrieval_mode == mode
    assert result.answer.answerable is True
    assert result.answer.citation_ids == ("E1",)
    assert result.generation.total_tokens == 320

    expected_chunk_id = "c1" if mode == "dense" else "c2"

    assert result.ranked_results[0].chunk.chunk_id == expected_chunk_id
    assert result.answer.citations[0].chunk.chunk_id == expected_chunk_id

    assert result.retrieval_seconds >= 0
    assert result.preparation_seconds >= 0
    assert result.total_seconds >= result.retrieval_seconds

    assert result.actual_budget_exceeded is False
    assert result.prompt_estimate_minus_actual == (
        result.prepared_prompt.estimated_prompt_tokens - 300
    )

    llm_client.generate_json.assert_called_once_with(
        result.prepared_prompt.messages,
    )


@pytest.mark.parametrize(
    ("split", "expected"),
    [("library", ["c0", "c5"]), ("validation", ["c0", "c1"])],
)
def test_hybrid_context_keeps_the_top_lexical_match_for_uploaded_pdfs(
    llm_client, split, expected
):
    chunks = [
        make_chunk(f"c{index}", "p1", f"Passage {index}").model_copy(
            update={"split": split}
        )
        for index in range(6)
    ]
    dense = [
        BM25RetrievalResult(rank, 1.0, chunk)
        for rank, chunk in enumerate(chunks, start=1)
    ]
    lexical = [
        BM25RetrievalResult(rank, 1.0, chunks[index])
        for rank, index in enumerate((5, 0, 1), start=1)
    ]
    ranked = tuple(HybridRetriever().fuse(dense, lexical))
    assert [hit.chunk.chunk_id for hit in ranked[:3]] == ["c0", "c1", "c5"]
    retriever = Mock(split=split)
    retriever.retrieve.return_value = ranked
    pipeline = RAGPipeline(
        retriever, llm_client, count_words, ContextBudget(target_context_tokens=10)
    )

    result = pipeline.answer("p1", "What was reported?")

    packed = result.prepared_prompt.packed_context
    assert [block.chunk.chunk_id for block in packed.selected] == expected
    assert [block.evidence_id for block in packed.selected] == ["E1", "E2"]
    assert packed.token_count <= packed.budget


@pytest.mark.parametrize("numbered", [True, False])
def test_study_evidence_stops_at_the_next_experiment_on_the_same_page(numbered):
    results_heading = "4.2.2 Result of User Study" if numbered else "User Study Results"
    simulation_heading = (
        "5 SIMULATION EVALUATION" if numbered else "Simulation Evaluation"
    )
    methods = make_chunk(
        "methods",
        "p1",
        f"{results_heading}\n\nParticipants completed the trial.",
    )
    results = make_chunk(
        "results",
        "p1",
        f"The treatment reduced resets.\n\n{simulation_heading}\n\nSimulators ran overnight.",
    ).model_copy(update={"section_index": 1})
    limits = make_chunk(
        "limits",
        "p1",
        "The simulated condition improved.\n\nOur approach has some limitations.\n\n"
        "We propose as future work to evaluate more settings.",
    ).model_copy(update={"section_index": 2})
    ranked = tuple(
        BM25RetrievalResult(index, 1.0, chunk)
        for index, chunk in enumerate((results, limits, methods), 1)
    )

    excerpts = measured_results(ranked, human_study=True)
    assert [hit.chunk.text for hit in excerpts] == [
        "The treatment reduced resets.",
        methods.text,
    ]
    assert excerpts[0].chunk.section_index == 1
    assert [hit.rank for hit in excerpts] == [1, 2]
    assert study_limitations(ranked)[0].chunk.text == (
        "Our approach has some limitations.\n\nWe propose as future work to evaluate more settings."
    )


def test_measured_results_prefers_a_results_section_after_study_design():
    chunks = [
        make_chunk("design", "p1", "4 USER STUDY\n\nWe predict fewer resets."),
        make_chunk("results", "p1", "5 RESULTS\n\nParticipants needed fewer resets."),
        make_chunk("discussion", "p1", "6 DISCUSSION\n\nThis approach has tradeoffs."),
    ]
    ranked = tuple(
        BM25RetrievalResult(
            index + 1, 1.0, chunk.model_copy(update={"section_index": index})
        )
        for index, chunk in enumerate(chunks)
    )

    assert [
        hit.chunk.chunk_id for hit in measured_results(ranked, human_study=True)
    ] == ["results"]


def test_pipeline_accepts_valid_abstention(
    retriever,
    llm_client,
):
    llm_client.generate_json.return_value = make_generation(
        {
            "answer": "unanswerable",
            "answerable": False,
            "citations": [],
        }
    )

    pipeline = RAGPipeline(
        retriever,
        llm_client,
        count_words,
    )

    result = pipeline.answer(
        "p1",
        "unknownterm",
        mode="bm25",
    )

    assert result.ranked_results == ()
    assert result.prepared_prompt.packed_context.selected == ()
    assert result.answer.answerable is False
    assert result.answer.citations == ()


def test_pipeline_propagates_invalid_citation(
    retriever,
    llm_client,
):
    llm_client.generate_json.return_value = make_generation(
        {
            "answer": "Adam",
            "answerable": True,
            "citations": ["E99"],
        }
    )

    pipeline = RAGPipeline(
        retriever,
        llm_client,
        count_words,
    )

    with pytest.raises(AnswerValidationError, match="Unknown evidence ID"):
        pipeline.answer("p1", "Adam")


def test_pipeline_propagates_api_failure(
    retriever,
    llm_client,
):
    llm_client.generate_json.side_effect = LLMGenerationError("API request failed.")

    pipeline = RAGPipeline(
        retriever,
        llm_client,
        count_words,
    )

    with pytest.raises(LLMGenerationError, match="API request failed"):
        pipeline.answer("p1", "Adam")


def test_pipeline_rejects_mismatched_completion_budget(
    retriever,
    llm_client,
):
    budget = ContextBudget(
        max_completion_tokens=512,
    )

    with pytest.raises(ValueError, match="completion token limits must match"):
        RAGPipeline(
            retriever,
            llm_client,
            count_words,
            budget,
        )


def test_pipeline_reports_actual_budget_overflow(
    retriever,
    llm_client,
):
    response = make_generation(
        {
            "answer": "Adam",
            "answerable": True,
            "citations": ["E1"],
        }
    )

    llm_client.generate_json.return_value = GenerationResult(
        model=response.model,
        raw_text=response.raw_text,
        data=response.data,
        prompt_tokens=4000,
        completion_tokens=200,
        total_tokens=4200,
        latency_seconds=response.latency_seconds,
        finish_reason=response.finish_reason,
    )

    pipeline = RAGPipeline(
        retriever,
        llm_client,
        count_words,
    )

    result = pipeline.answer("p1", "Adam")

    assert result.actual_budget_exceeded is True


def test_paper_retriever_reranker_modes_toggle_and_fallback(index_data, query_encoder, llm_client):
    chunks, windows, embeddings = index_data
    reranker = Mock()
    reranker.rerank.side_effect = lambda query, candidates, top_n=25: (
        RerankedRetrievalResult(
            rank=1,
            score=0.99,
            chunk=candidates[1].chunk,
            initial_rank=candidates[1].rank,
            initial_score=candidates[1].score,
            rerank_score=0.99,
            dense_rank=getattr(candidates[1], "dense_rank", None),
            bm25_rank=getattr(candidates[1], "bm25_rank", None),
        ),
        RerankedRetrievalResult(
            rank=2,
            score=0.10,
            chunk=candidates[0].chunk,
            initial_rank=candidates[0].rank,
            initial_score=candidates[0].score,
            rerank_score=0.10,
            dense_rank=getattr(candidates[0], "dense_rank", None),
            bm25_rank=getattr(candidates[0], "bm25_rank", None),
        ),
    )

    base_retriever = PaperRetriever(chunks, windows, embeddings, query_encoder)
    baseline_hybrid = base_retriever.retrieve("p1", "Adam", mode="hybrid")
    assert [hit.chunk.chunk_id for hit in baseline_hybrid] == ["c2", "c1"]

    reranked_retriever = PaperRetriever(
        chunks,
        windows,
        embeddings,
        query_encoder,
        reranker=reranker,
        rerank_top_n=2,
        reranker_allow_fallback=False,
    )

    # Dense and BM25 modes never call the reranker
    reranked_retriever.retrieve("p1", "Adam", mode="dense")
    reranked_retriever.retrieve("p1", "Adam", mode="bm25")
    reranker.rerank.assert_not_called()

    # use_reranker=False produces bit-identical RRF output
    disabled = reranked_retriever.retrieve("p1", "Adam", mode="hybrid", use_reranker=False)
    assert disabled == baseline_hybrid
    reranker.rerank.assert_not_called()

    # Hybrid with reranker enabled promotes c1 over c2
    enabled = reranked_retriever.retrieve("p1", "Adam", mode="hybrid")
    assert [hit.chunk.chunk_id for hit in enabled] == ["c1", "c2"]
    assert isinstance(enabled[0], RerankedRetrievalResult)
    reranker.rerank.assert_called_once()

    # Fallback=False raises RerankerUnavailableError on failure
    broken_reranker = Mock()
    broken_reranker.rerank.side_effect = RuntimeError("rerank boom")
    with pytest.raises(RerankerUnavailableError, match="rerank boom"):
        reranked_retriever.retrieve(
            "p1",
            "Adam",
            mode="hybrid",
            reranker=broken_reranker,
            reranker_allow_fallback=False,
        )

    # Fallback=True logs warning and returns exact RRF tuple
    recovered = reranked_retriever.retrieve(
        "p1",
        "Adam",
        mode="hybrid",
        reranker=broken_reranker,
        reranker_allow_fallback=True,
    )
    assert recovered == baseline_hybrid

    # RAGPipeline forwards reranker parameters when provided, and leaves mocks clean when omitted
    pipeline = RAGPipeline(
        base_retriever,
        llm_client,
        count_words,
        reranker=reranker,
        rerank_top_n=2,
    )
    result = pipeline.answer("p1", "Adam", mode="hybrid")
    assert [hit.chunk.chunk_id for hit in result.ranked_results] == ["c1", "c2"]


def test_rag_pipeline_does_not_pass_reranker_kwargs_when_inactive(llm_client):
    chunk = make_chunk("c1", "p1", "Adam")
    ranked = (BM25RetrievalResult(1, 1.0, chunk),)

    class StrictRetriever:
        split = "validation"

        def retrieve(self, paper_id, question, mode="hybrid", include_subtables=True):
            return ranked

    pipeline = RAGPipeline(StrictRetriever(), llm_client, count_words)
    result = pipeline.answer("p1", "Adam")
    assert result.ranked_results == ranked


def test_compare_papers_forwards_reranker_to_paper_retriever():
    c1 = make_chunk("c1", "p1", "Paper 1 measured 10 ms.")
    c2 = make_chunk("c2", "p2", "Paper 2 measured 20 ms.")
    w1 = make_window(c1, 0, 0, len(c1.text))
    w2 = make_window(c2, 0, 0, len(c2.text))

    embedder = SimpleNamespace(
        encode_query=lambda _q: np.asarray([1.0, 0.0], dtype=np.float32)
    )
    dense_retriever = WindowedDenseRetriever(embedder)
    dense_retriever.chunks = [c1, c2]
    dense_retriever.windows = [w1, w2]
    dense_retriever.embeddings = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)

    reranker = Mock()
    reranker.rerank.side_effect = lambda query, candidates, top_n=25: tuple(
        RerankedRetrievalResult(
            rank=idx,
            score=1.0 / idx,
            chunk=hit.chunk,
            initial_rank=hit.rank,
            initial_score=hit.score,
            rerank_score=1.0 / idx,
        )
        for idx, hit in enumerate(candidates, start=1)
    )

    llm = Mock()
    llm.config = SimpleNamespace(api_mode="openai", max_completion_tokens=1536)
    llm.generate_json.return_value = make_generation(
        {
            "claims": [
                {
                    "text": "Paper 1 measured 10 ms and Paper 2 measured 20 ms.",
                    "citations": [
                        {"evidence_id": "E1", "quote": "10 ms"},
                        {"evidence_id": "E2", "quote": "20 ms"},
                    ],
                }
            ]
        }
    )

    answer = compare_papers(
        question="Compare the latency of both papers.",
        retriever=dense_retriever,
        paper_titles={"p1": "Paper 1", "p2": "Paper 2"},
        llm_client=llm,
        count_tokens=count_words,
        budget=ContextBudget.for_comparison(1536),
        cited_claims=True,
        reranker=reranker,
        rerank_top_n=10,
    )
    assert answer.answerable is True
    assert reranker.rerank.call_count == 2
    for call in reranker.rerank.call_args_list:
        assert call.kwargs["top_n"] == 10
