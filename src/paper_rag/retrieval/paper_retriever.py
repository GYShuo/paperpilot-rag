from collections import OrderedDict, defaultdict
from collections.abc import Callable
from logging import getLogger
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np

from paper_rag.retrieval.bm25_retriever import BM25Retriever
from paper_rag.retrieval.embedder import TextEmbedder
from paper_rag.retrieval.hybrid_retriever import (
    HybridRetriever,
    RankedChunkLike,
)
from paper_rag.retrieval.reranker import (
    CrossEncoderReranker,
    RerankerUnavailableError,
)
from paper_rag.retrieval.windowed_dense_retriever import WindowedRetrievalResult
from paper_rag.retrieval.windowed_index_store import (
    IndexModelMismatchError,
    WindowedIndexStore,
)
from paper_rag.schemas import EmbeddingWindow, SentenceTokenChunk

logger = getLogger(__name__)

RetrievalMode = Literal["dense", "bm25", "hybrid"]


def _is_subtable(chunk: SentenceTokenChunk) -> bool:
    return chunk.kind == "table" and any(
        line.startswith("Subtable ") and line.removeprefix("Subtable ").isdigit()
        for line in chunk.text.splitlines()[:-1]
    )


class PaperRetriever:
    """Retrieve V2 parent chunks within a known paper."""

    def __init__(
        self,
        chunks: list[SentenceTokenChunk],
        windows: list[EmbeddingWindow],
        embeddings: np.ndarray,
        encode_query: Callable[[str], np.ndarray],
        *,
        reranker: CrossEncoderReranker | None = None,
        rerank_top_n: int = 25,
        reranker_allow_fallback: bool = False,
    ) -> None:
        if isinstance(rerank_top_n, bool) or not isinstance(rerank_top_n, int) or rerank_top_n <= 0:
            raise ValueError("rerank_top_n must be a positive integer.")
        if not chunks or not windows:
            raise ValueError("Parent chunks and windows cannot be empty.")

        vectors = np.asarray(embeddings, dtype=np.float32)

        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(windows)
            or vectors.shape[1] == 0
        ):
            raise ValueError("Invalid window embedding matrix shape.")

        if not np.isfinite(vectors).all():
            raise ValueError("Window embeddings contain invalid values.")

        chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}

        if len(chunks_by_id) != len(chunks):
            raise ValueError("Duplicate parent chunk IDs.")

        splits = {chunk.split for chunk in chunks}

        if len(splits) != 1:
            raise ValueError("All chunks must belong to the same split.")

        self.split = next(iter(splits))

        chunks_by_paper = defaultdict(list)

        for chunk in chunks:
            chunks_by_paper[chunk.paper_id].append(chunk)

        rows_by_paper = defaultdict(list)
        covered_parent_ids = set()
        seen_window_ids = set()

        for row, window in enumerate(windows):
            if window.window_id in seen_window_ids:
                raise ValueError(f"Duplicate window ID: {window.window_id}")

            seen_window_ids.add(window.window_id)

            parent = chunks_by_id.get(window.parent_chunk_id)

            if parent is None:
                raise ValueError(f"Unknown parent chunk: {window.parent_chunk_id}")

            if window.paper_id != parent.paper_id or window.split != parent.split:
                raise ValueError(f"Window source mismatch: {window.window_id}")

            rows_by_paper[window.paper_id].append(row)
            covered_parent_ids.add(window.parent_chunk_id)

        if covered_parent_ids != set(chunks_by_id):
            raise ValueError("Some parent chunks have no embedding windows.")

        self._chunks_by_id = chunks_by_id
        self._chunks_by_paper = dict(chunks_by_paper)

        self._rows_by_paper = {
            paper_id: np.asarray(rows, dtype=np.int64)
            for paper_id, rows in rows_by_paper.items()
        }

        self._windows = tuple(windows)
        self._embeddings = vectors
        self._encode_query = encode_query

        self._bm25 = BM25Retriever()
        self._bm25.build_index(chunks)
        self._subtable_ids = frozenset(
            chunk.chunk_id for chunk in chunks if _is_subtable(chunk)
        )
        self._bm25_without_subtables = self._bm25
        if 0 < len(self._subtable_ids) < len(chunks):
            regular = [
                chunk for chunk in chunks if chunk.chunk_id not in self._subtable_ids
            ]
            self._bm25_without_subtables = BM25Retriever()
            self._bm25_without_subtables.build_index(regular)

        self._hybrid = HybridRetriever()
        self._reranker = reranker
        self._rerank_top_n = rerank_top_n
        self._reranker_allow_fallback = reranker_allow_fallback

    @classmethod
    def from_store(
        cls,
        store: WindowedIndexStore,
        embedder: TextEmbedder,
        show_progress_bar: bool = True,
        *,
        reranker: CrossEncoderReranker | None = None,
        rerank_top_n: int = 25,
        reranker_allow_fallback: bool = False,
    ) -> "PaperRetriever":
        """Restore persisted embeddings without encoding the corpus again."""

        chunks, windows, embeddings, manifest = store.load(
            expected_model_name=embedder.model_name,
            show_progress_bar=show_progress_bar,
        )

        index_model = manifest.get("model_name") or manifest.get("embedding_model")
        index_dim = manifest.get("embedding_dimension")
        if index_dim is not None and index_dim != embedder.dimension:
            raise IndexModelMismatchError(
                "Embedding dimension does not match saved index.",
                index_model=index_model if isinstance(index_model, str) else None,
                expected_model=embedder.model_name,
                index_dimension=index_dim if isinstance(index_dim, int) else None,
                expected_dimension=embedder.dimension,
            )

        index_max_seq = manifest.get("max_sequence_length")
        if index_max_seq is not None and index_max_seq != embedder.max_seq_length:
            raise IndexModelMismatchError(
                "Model sequence length does not match saved index.",
                index_model=index_model if isinstance(index_model, str) else None,
                expected_model=embedder.model_name,
                index_dimension=index_dim if isinstance(index_dim, int) else None,
                expected_dimension=embedder.dimension,
            )

        return cls(
            chunks=chunks,
            windows=windows,
            embeddings=embeddings,
            encode_query=embedder.encode_query,
            reranker=reranker,
            rerank_top_n=rerank_top_n,
            reranker_allow_fallback=reranker_allow_fallback,
        )

    @property
    def paper_ids(self) -> frozenset[str]:
        return frozenset(self._chunks_by_paper)

    def _rank_dense(
        self,
        paper_id: str,
        question: str,
        excluded: frozenset[str],
    ) -> list[WindowedRetrievalResult]:
        """Rank every parent chunk by its highest-scoring window."""

        query = np.asarray(
            self._encode_query(question),
            dtype=np.float32,
        )

        expected_shape = (self._embeddings.shape[1],)

        if query.shape != expected_shape:
            raise ValueError("Query embedding dimension mismatch.")

        if not np.isfinite(query).all():
            raise ValueError("Query embedding contains invalid values.")

        rows = self._rows_by_paper[paper_id]

        scores = self._embeddings[rows] @ query

        if not np.isfinite(scores).all():
            raise ValueError("Dense retrieval produced invalid scores.")

        order = np.argsort(-scores, kind="stable")

        results = []
        seen_parent_ids = set()

        for position in order:
            row = int(rows[int(position)])
            window = self._windows[row]
            parent_id = window.parent_chunk_id

            if parent_id in seen_parent_ids or parent_id in excluded:
                continue

            seen_parent_ids.add(parent_id)

            results.append(
                WindowedRetrievalResult(
                    rank=len(results) + 1,
                    score=float(scores[int(position)]),
                    chunk=self._chunks_by_id[parent_id],
                    matched_window=window,
                )
            )

        expected = sum(
            chunk.chunk_id not in excluded for chunk in self._chunks_by_paper[paper_id]
        )
        if len(results) != expected:
            raise ValueError(
                "Dense ranking does not cover every eligible parent chunk."
            )

        return results

    def retrieve(
        self,
        paper_id: str,
        question: str,
        mode: RetrievalMode = "hybrid",
        *,
        include_subtables: bool = True,
        use_reranker: bool | None = None,
        reranker: CrossEncoderReranker | None = None,
        rerank_top_n: int | None = None,
        reranker_allow_fallback: bool | None = None,
    ) -> tuple[RankedChunkLike, ...]:
        """Return complete within-paper rankings for the selected method."""

        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        question = question.strip()

        if not question:
            raise ValueError("Question must not be empty.")

        if paper_id not in self._chunks_by_paper:
            raise ValueError(f"Paper not found in index: {paper_id}")

        excluded: frozenset[str] = frozenset()
        bm25 = self._bm25
        if not include_subtables and any(
            chunk.chunk_id not in self._subtable_ids
            for chunk in self._chunks_by_paper[paper_id]
        ):
            excluded = self._subtable_ids
            bm25 = self._bm25_without_subtables

        if mode == "bm25":
            return tuple(
                bm25.search(
                    query=question,
                    paper_id=paper_id,
                )
            )

        dense_results = self._rank_dense(paper_id, question, excluded)

        if mode == "dense":
            return tuple(dense_results)

        bm25_results = bm25.search(
            query=question,
            paper_id=paper_id,
        )

        fused = self._hybrid.fuse(
            dense_results=dense_results,
            bm25_results=bm25_results,
        )

        active_reranker = reranker if reranker is not None else self._reranker
        active_top_n = rerank_top_n if rerank_top_n is not None else self._rerank_top_n
        allow_fallback = (
            reranker_allow_fallback
            if reranker_allow_fallback is not None
            else self._reranker_allow_fallback
        )

        if active_reranker is not None and (
            use_reranker is None or use_reranker is True
        ):
            try:
                return active_reranker.rerank(
                    question,
                    fused,
                    top_n=active_top_n,
                )
            except (RerankerUnavailableError, OSError, RuntimeError, ValueError) as exc:
                if allow_fallback:
                    logger.warning(
                        "Cross-Encoder reranker failed; falling back to RRF ranking: %s",
                        exc,
                    )
                    return tuple(fused)
                if isinstance(exc, RerankerUnavailableError):
                    raise
                raise RerankerUnavailableError(
                    f"Cross-Encoder reranker failed: {exc}"
                ) from exc

        return tuple(fused)


class PaperRetrieverCache:
    """Thread-safe LRU cache for per-paper PaperRetriever instances."""

    def __init__(self, maxsize: int = 32) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be at least 1.")
        self.maxsize = maxsize
        self._lock = Lock()
        self._entries: OrderedDict[tuple[str, str], PaperRetriever] = OrderedDict()
        self._paper_epochs: dict[str, int] = {}
        self._key_epochs: dict[tuple[str, str], int] = {}
        self._global_epoch = 0

    @staticmethod
    def _normalize_dir(index_dir: str | Path) -> str:
        return str(Path(index_dir).resolve())

    def get_or_load(
        self,
        paper_id: str,
        index_dir: str | Path,
        embedder: TextEmbedder,
        *,
        loader: Callable[[WindowedIndexStore, TextEmbedder], PaperRetriever]
        | None = None,
    ) -> PaperRetriever:
        normalized_dir = self._normalize_dir(index_dir)
        key = (paper_id, normalized_dir)

        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached
            paper_epoch = self._paper_epochs.get(paper_id, 0)
            key_epoch = self._key_epochs.get(key, 0)
            global_epoch = self._global_epoch

        load_fn = (
            loader
            if loader is not None
            else lambda store, active_embedder: PaperRetriever.from_store(
                store, active_embedder, show_progress_bar=False
            )
        )
        store = WindowedIndexStore(normalized_dir)
        retriever = load_fn(store, embedder)

        if paper_id not in retriever.paper_ids:
            raise ValueError("Index and paper ID do not match.")

        with self._lock:
            if (
                self._paper_epochs.get(paper_id, 0) == paper_epoch
                and self._key_epochs.get(key, 0) == key_epoch
                and self._global_epoch == global_epoch
            ):
                self._entries[key] = retriever
                self._entries.move_to_end(key)
                while len(self._entries) > self.maxsize:
                    self._entries.popitem(last=False)

        return retriever

    def invalidate(
        self, paper_id: str, index_dir: str | Path | None = None
    ) -> int:
        with self._lock:
            if index_dir is None:
                self._paper_epochs[paper_id] = (
                    self._paper_epochs.get(paper_id, 0) + 1
                )
                matching = [key for key in self._entries if key[0] == paper_id]
                for key in matching:
                    del self._entries[key]
                return len(matching)

            key = (paper_id, self._normalize_dir(index_dir))
            self._key_epochs[key] = self._key_epochs.get(key, 0) + 1
            if key in self._entries:
                del self._entries[key]
                return 1
            return 0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._paper_epochs.clear()
            self._key_epochs.clear()
            self._global_epoch += 1
