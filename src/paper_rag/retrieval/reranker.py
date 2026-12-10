from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from threading import RLock

import numpy as np

from paper_rag.retrieval.embedder import resolve_embed_device
from paper_rag.retrieval.hybrid_retriever import RankedChunkLike
from paper_rag.schemas import SentenceTokenChunk


class RerankerUnavailableError(RuntimeError):
    """Raised when the Cross-Encoder reranker cannot be loaded or executed."""


@dataclass(frozen=True)
class RerankedRetrievalResult:
    """A parent chunk reranked by a local Cross-Encoder."""

    rank: int
    score: float
    chunk: SentenceTokenChunk
    initial_rank: int
    initial_score: float
    rerank_score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None


class CrossEncoderReranker:
    """Thread-safe local Cross-Encoder reranker for retrieved parent chunks."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: str | None = None,
        batch_size: int = 16,
        max_length: int | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Reranker model name cannot be empty.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if max_length is not None and (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or max_length <= 0
        ):
            raise ValueError("max_length must be a positive integer.")

        self.model_name = model_name.strip()
        self.device = resolve_embed_device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self._lock = RLock()

        try:
            from sentence_transformers import CrossEncoder

            kwargs: dict[str, object] = {"device": self.device}
            if max_length is not None:
                kwargs["max_length"] = max_length
            self.model = CrossEncoder(self.model_name, **kwargs)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise RerankerUnavailableError(
                f"Unable to load Cross-Encoder reranker '{self.model_name}': {exc}"
            ) from exc

    def score_pairs(self, query: str, texts: Sequence[str]) -> np.ndarray:
        """Score query-passage pairs with the Cross-Encoder."""
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if not texts:
            return np.empty((0,), dtype=np.float32)

        pairs = [(query, text) for text in texts]
        lock = getattr(self, "_lock", None) or nullcontext()
        with lock:
            raw_scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )

        scores = np.asarray(raw_scores, dtype=np.float32)
        if scores.ndim != 1 or len(scores) != len(texts):
            raise ValueError(
                f"Reranker score shape mismatch: expected ({len(texts)},), got {scores.shape}."
            )
        if not np.isfinite(scores).all():
            raise ValueError("Reranker produced non-finite scores.")
        return scores

    def rerank(
        self,
        query: str,
        candidates: Sequence[RankedChunkLike],
        *,
        top_n: int = 25,
    ) -> tuple[RankedChunkLike, ...]:
        """Rerank the top-N candidates while preserving contiguous ranks for the tail."""
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
            raise ValueError("top_n must be a positive integer.")
        if not candidates:
            return ()

        head = list(candidates[:top_n])
        tail = list(candidates[top_n:])
        scores = self.score_pairs(query, [hit.chunk.text for hit in head])

        scored_head = sorted(
            zip(scores.tolist(), head, strict=True),
            key=lambda item: (-float(item[0]), item[1].rank, item[1].chunk.chunk_id),
        )

        reranked: list[RankedChunkLike] = [
            RerankedRetrievalResult(
                rank=rank,
                score=float(rerank_score),
                chunk=hit.chunk,
                initial_rank=hit.rank,
                initial_score=float(hit.score),
                rerank_score=float(rerank_score),
                dense_rank=getattr(hit, "dense_rank", None),
                bm25_rank=getattr(hit, "bm25_rank", None),
            )
            for rank, (rerank_score, hit) in enumerate(scored_head, start=1)
        ]

        next_rank = len(reranked) + 1
        for tail_offset, hit in enumerate(tail):
            reranked.append(replace(hit, rank=next_rank + tail_offset))

        return tuple(reranked)
