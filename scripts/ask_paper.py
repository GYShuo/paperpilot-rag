import argparse
import sqlite3
from pathlib import Path

from paper_rag.data.paper_library import PaperLibrary, PaperRecord
from paper_rag.data.storage import storage_paths
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.token_counter import GPTOSSTokenCounter
from paper_rag.pipeline.rag_pipeline import RAGPipeline, RAGResult
from paper_rag.retrieval.embedder import DEFAULT_MODEL_NAME, TextEmbedder
from paper_rag.retrieval.paper_retriever import PaperRetriever
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore

DEFAULT_DATABASE_PATH = storage_paths().database


def select_registered_paper(database_path: Path, paper_id: str | None) -> PaperRecord:
    """Resolve a paper in the catalog before opening its index."""
    if not database_path.is_file():
        raise FileNotFoundError(f"Paper library not found at {database_path}")

    records = PaperLibrary(database_path).list_papers()
    if paper_id is None:
        if not records:
            raise ValueError("No papers registered. Import a PDF first.")
        if len(records) != 1:
            raise ValueError(
                "--paper-id is required when the library has multiple papers."
            )
        (record,) = records
    else:
        record = next((item for item in records if item.paper_id == paper_id), None)
        if record is None:
            raise ValueError(f"Paper ID is not registered: {paper_id}")

    if record.status != "ready":
        raise ValueError(f"Paper is not ready: {record.paper_id} ({record.status})")

    return record


def print_answer(result: RAGResult) -> None:
    if not result.answer.answerable:
        print("Answer: The indexed paper does not provide enough evidence.")
        return

    print(f"Answer: {result.answer.answer}")
    print("\nCitations:")
    for citation in result.answer.citations:
        chunk = citation.chunk
        print(f"\n[{citation.evidence_id}] {chunk.section_name}")
        print(chunk.text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask a question about one indexed paper.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--index-dir", type=Path, help="Use a V2 index directly.")
    source.add_argument(
        "--db", type=Path, help="Use an alternate paper library database."
    )
    parser.add_argument("--question", required=True)
    parser.add_argument("--paper-id")
    parser.add_argument("--mode", choices=("dense", "bm25", "hybrid"), default="hybrid")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    question = args.question.strip()
    if not question:
        parser.error("--question must not be empty.")

    index_dir = args.index_dir
    paper_id = args.paper_id
    registered = None

    if index_dir is None:
        try:
            registered = select_registered_paper(
                args.db or DEFAULT_DATABASE_PATH, paper_id
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            parser.error(str(exc))

        index_dir = Path(registered.index_dir)
        paper_id = registered.paper_id

    store = WindowedIndexStore(index_dir)
    if not store.exists():
        parser.error(f"No complete V2 index found at {index_dir}")

    config = LLMConfig()
    counter = GPTOSSTokenCounter(config.model)
    embedder = TextEmbedder(model_name=DEFAULT_MODEL_NAME, device=args.device)
    retriever = PaperRetriever.from_store(store, embedder, show_progress_bar=False)

    if paper_id is None:
        if len(retriever.paper_ids) != 1:
            parser.error(
                "--paper-id is required when the index contains multiple papers."
            )
        (paper_id,) = retriever.paper_ids

    if paper_id not in retriever.paper_ids:
        parser.error(f"Paper ID is not present in the index: {paper_id}")

    client = LLMClient(config)
    try:
        pipeline = RAGPipeline(
            retriever=retriever,
            llm_client=client,
            count_tokens=counter.count,
        )
        result = pipeline.answer(paper_id=paper_id, question=question, mode=args.mode)
        if registered is not None:
            print(f"Paper: {registered.title}")
            print(f"Paper ID: {registered.paper_id}\n")
        print_answer(result)
    finally:
        client.close()


if __name__ == "__main__":
    main()
