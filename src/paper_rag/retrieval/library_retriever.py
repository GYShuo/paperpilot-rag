from collections.abc import Sequence

import numpy as np

from paper_rag.data.paper_library import PaperLibrary
from paper_rag.retrieval.embedder import TextEmbedder
from paper_rag.retrieval.windowed_dense_retriever import WindowedDenseRetriever
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore
from paper_rag.schemas import EmbeddingWindow, SentenceTokenChunk


def load_library_retriever(
    library: PaperLibrary,
    embedder: TextEmbedder,
    paper_ids: Sequence[str] | None = None,
) -> tuple[WindowedDenseRetriever, dict[str, str]]:
    """Load a shared Dense index over selected or all ready papers."""
    records = {record.paper_id: record for record in library.list_papers()}

    if paper_ids is None:
        selected = [record for record in records.values() if record.status == "ready"]
    else:
        selected = []
        for paper_id in dict.fromkeys(paper_ids):
            record = records.get(paper_id)
            if record is None:
                raise ValueError(f"Paper ID is not registered: {paper_id}")
            if record.status != "ready":
                raise ValueError(f"Paper is not ready: {paper_id} ({record.status})")
            selected.append(record)

    if not selected:
        raise ValueError("No ready papers in the selected scope.")

    chunks: list[SentenceTokenChunk] = []
    windows: list[EmbeddingWindow] = []
    matrices: list[np.ndarray] = []
    titles: dict[str, str] = {}

    for record in selected:
        stored_chunks, stored_windows, matrix, manifest = WindowedIndexStore(
            record.index_dir
        ).load(
            expected_model_name=embedder.model_name,
            show_progress_bar=False,
        )

        if {chunk.paper_id for chunk in stored_chunks} != {record.paper_id}:
            raise ValueError(
                f"Index does not match registered paper: {record.paper_id}"
            )
        if manifest["max_sequence_length"] != embedder.max_seq_length:
            raise ValueError(
                f"Index token limit does not match model: {record.paper_id}"
            )

        chunks.extend(stored_chunks)
        windows.extend(stored_windows)
        matrices.append(matrix)
        titles[record.paper_id] = record.title

    if len({chunk.split for chunk in chunks}) != 1:
        raise ValueError("Selected paper indexes must share the same dataset split.")

    retriever = WindowedDenseRetriever(embedder)
    retriever.load_index(chunks, windows, np.concatenate(matrices, axis=0))
    return retriever, titles
