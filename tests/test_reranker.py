import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from paper_rag.generation.context_packer import prioritize_lexical_match
from paper_rag.retrieval.bm25_retriever import BM25RetrievalResult
from paper_rag.retrieval.hybrid_retriever import HybridRetrievalResult
from paper_rag.retrieval.reranker import (
    CrossEncoderReranker,
    RerankedRetrievalResult,
    RerankerUnavailableError,
)
from paper_rag.schemas import SentenceTokenChunk


def _chunk(chunk_id: str, text: str) -> SentenceTokenChunk:
    return SentenceTokenChunk(
        chunk_id=chunk_id,
        paper_id="p1",
        split="library",
        section_index=0,
        section_name="Results",
        text=text,
        token_count=len(text.split()),
        sentence_count=1,
    )


def test_cross_encoder_reranker_init_lazy_import_and_failure(monkeypatch):
    fake_model = SimpleNamespace(predict=Mock(return_value=np.array([0.5], dtype=np.float32)))
    ctor = Mock(return_value=fake_model)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=ctor),
    )
    monkeypatch.setenv("PAPERPILOT_EMBED_DEVICE", "cpu")

    reranker = CrossEncoderReranker(
        model_name="BAAI/bge-reranker-base",
        batch_size=8,
        max_length=512,
    )
    assert reranker.device == "cpu"
    ctor.assert_called_once_with(
        "BAAI/bge-reranker-base",
        device="cpu",
        max_length=512,
    )

    failing_ctor = Mock(side_effect=OSError("offline cache miss"))
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=failing_ctor),
    )
    with pytest.raises(RerankerUnavailableError, match="offline cache miss"):
        CrossEncoderReranker(model_name="BAAI/bge-reranker-base")


def test_cross_encoder_reranker_validation_and_score_pairs(monkeypatch):
    predict = Mock(return_value=np.array([0.2, 0.9], dtype=np.float32))
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=Mock(return_value=SimpleNamespace(predict=predict))),
    )
    reranker = CrossEncoderReranker(device="cpu", batch_size=4)

    empty = reranker.score_pairs("valid query", [])
    assert empty.shape == (0,)
    assert empty.dtype == np.float32
    predict.assert_not_called()

    scores = reranker.score_pairs("valid query", ["doc a", "doc b"])
    np.testing.assert_allclose(scores, np.array([0.2, 0.9], dtype=np.float32))
    predict.assert_called_once_with(
        [("valid query", "doc a"), ("valid query", "doc b")],
        batch_size=4,
        show_progress_bar=False,
    )

    with pytest.raises(TypeError, match="Query must be a string"):
        reranker.score_pairs(123, ["doc"])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Query cannot be empty"):
        reranker.score_pairs("   ", ["doc"])

    predict.return_value = np.array([np.nan, 0.5], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        reranker.score_pairs("query", ["a", "b"])

    predict.return_value = np.array([[0.1, 0.2]], dtype=np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        reranker.score_pairs("query", ["a", "b"])


def test_cross_encoder_reranker_rerank_top_n_tail_and_tie_break(monkeypatch):
    def fake_predict(pairs, batch_size=16, show_progress_bar=False):
        score_map = {
            "passage 1": 0.1,
            "passage 2": 0.8,
            "passage 3": 0.8,
        }
        return np.array([score_map[text] for _, text in pairs], dtype=np.float32)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(
            CrossEncoder=Mock(return_value=SimpleNamespace(predict=fake_predict))
        ),
    )
    reranker = CrossEncoderReranker(device="cpu")

    candidates = [
        HybridRetrievalResult(
            rank=idx,
            score=1.0 / (60 + idx),
            chunk=_chunk(f"c{idx}", f"passage {idx}"),
            dense_rank=idx,
            bm25_rank=1 if idx == 3 else None,
            dense_score=1.0 / idx,
            bm25_score=2.0 if idx == 3 else None,
            dense_contribution=1.0 / (60 + idx),
            bm25_contribution=1.0 / 61 if idx == 3 else 0.0,
        )
        for idx in range(1, 6)
    ]

    assert reranker.rerank("question", ()) == ()
    with pytest.raises(ValueError, match="top_n"):
        reranker.rerank("question", candidates, top_n=0)

    reranked = reranker.rerank("question", candidates, top_n=3)
    assert [hit.rank for hit in reranked] == [1, 2, 3, 4, 5]
    # c2 and c3 tie on rerank_score=0.8 -> c2 stays ahead of c3 by initial rank
    assert [hit.chunk.chunk_id for hit in reranked] == ["c2", "c3", "c1", "c4", "c5"]

    assert isinstance(reranked[0], RerankedRetrievalResult)
    assert reranked[0].initial_rank == 2
    assert reranked[0].rerank_score == pytest.approx(0.8)
    assert reranked[1].bm25_rank == 1
    assert isinstance(reranked[3], HybridRetrievalResult)
    assert reranked[3].rank == 4
    assert reranked[4].rank == 5

    # prioritize_lexical_match recognizes bm25_rank == 1 on RerankedRetrievalResult
    moved = (reranked[0], reranked[2], reranked[1], reranked[3], reranked[4])
    reordered = tuple(
        type(hit)(**{**hit.__dict__, "rank": rank})
        for rank, hit in enumerate(moved, start=1)
    )
    prioritized = prioritize_lexical_match(reordered)
    assert [hit.chunk.chunk_id for hit in prioritized[:3]] == ["c2", "c3", "c1"]
    assert [hit.rank for hit in prioritized] == [1, 2, 3, 4, 5]


def test_cross_encoder_reranker_thread_safety(monkeypatch):
    def fake_predict(pairs, batch_size=16, show_progress_bar=False):
        return np.array([float(len(text)) for _, text in pairs], dtype=np.float32)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(
            CrossEncoder=Mock(return_value=SimpleNamespace(predict=fake_predict))
        ),
    )
    reranker = CrossEncoderReranker(device="cpu")
    candidates = [
        BM25RetrievalResult(1, 1.0, _chunk("c1", "short")),
        BM25RetrievalResult(2, 0.5, _chunk("c2", "much longer passage")),
    ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(reranker.rerank, f"query {i}", candidates, top_n=2)
            for i in range(8)
        ]
        for future in futures:
            out = future.result(timeout=5)
            assert [hit.chunk.chunk_id for hit in out] == ["c2", "c1"]
