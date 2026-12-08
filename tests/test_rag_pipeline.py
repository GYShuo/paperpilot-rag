from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from paper_rag.generation.answer_parser import AnswerValidationError
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.llm_client import GenerationResult, LLMGenerationError
from paper_rag.pipeline.rag_pipeline import RAGPipeline
from paper_rag.pipeline.study_evidence import measured_results, study_limitations
from paper_rag.retrieval.bm25_retriever import BM25RetrievalResult, BM25Retriever
from paper_rag.retrieval.hybrid_retriever import HybridRetriever
from paper_rag.retrieval.paper_retriever import PaperRetriever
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
