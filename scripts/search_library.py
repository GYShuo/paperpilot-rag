import argparse
import sqlite3
from pathlib import Path

from paper_rag.data.paper_library import PaperLibrary
from paper_rag.data.storage import storage_paths
from paper_rag.generation.context_packer import ContextBudget, pack_context
from paper_rag.generation.token_counter import GPTOSSTokenCounter
from paper_rag.retrieval.embedder import TextEmbedder
from paper_rag.retrieval.library_retriever import load_library_retriever

DEFAULT_DATABASE_PATH = storage_paths().database


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search across indexed library papers."
    )
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true", help="Search all ready papers.")
    scope.add_argument(
        "--paper-id", action="append", help="Select a paper; repeat as needed."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--context-tokens", type=int, default=2048)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    question = args.question.strip()
    if not question:
        parser.error("--question must not be empty.")
    if args.top_k <= 0:
        parser.error("--top-k must be positive.")
    if args.context_tokens <= 0:
        parser.error("--context-tokens must be positive.")
    if not args.db.is_file():
        parser.error(f"Paper library not found at {args.db}")

    library = PaperLibrary(args.db)
    embedder = TextEmbedder(device=args.device)
    try:
        retriever, titles = load_library_retriever(library, embedder, args.paper_id)
    except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
        parser.error(str(exc))
    ranked = retriever.search(question, top_k=args.top_k)
    counter = GPTOSSTokenCounter("gpt-oss-20b")
    context = pack_context(
        ranked,
        counter.count,
        ContextBudget(target_context_tokens=args.context_tokens),
        paper_titles=titles,
    )

    print(f"Papers searched: {len(titles)}")
    for hit in ranked:
        chunk = hit.chunk
        print(
            f"{hit.rank:>2}. {hit.score:.4f} | {titles[chunk.paper_id]} | {chunk.section_name}"
        )

    print()
    print(f"Evidence blocks: {len(context.selected)}")
    print(f"Context tokens: {context.token_count}/{context.budget}")
    if context.selected:
        print(context.text)
    else:
        print("No complete evidence block fits the context budget.")


if __name__ == "__main__":
    main()
