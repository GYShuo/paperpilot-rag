import argparse
import sqlite3
from pathlib import Path

from paper_rag.data.paper_library import PaperLibrary
from paper_rag.data.storage import storage_paths
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.context_packer import COMPARISON_CONTEXT_TOKENS, ContextBudget
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.token_counter import PromptTokenCounter
from paper_rag.pipeline.paper_comparison import compare_papers
from paper_rag.retrieval.embedder import TextEmbedder
from paper_rag.retrieval.library_retriever import load_library_retriever

DEFAULT_DATABASE_PATH = storage_paths().database


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare selected library papers with source citations."
    )
    parser.add_argument("--paper-id", action="append", required=True)
    parser.add_argument("--db", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--context-tokens", type=int, default=COMPARISON_CONTEXT_TOKENS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    paper_ids = list(dict.fromkeys(args.paper_id))
    question = args.question.strip()
    if not question:
        parser.error("--question must not be empty.")
    if len(paper_ids) < 2:
        parser.error("Repeat --paper-id to select at least two different papers.")
    if args.top_k < len(paper_ids):
        parser.error("--top-k must be at least the number of selected papers.")
    if args.context_tokens <= 0:
        parser.error("--context-tokens must be positive.")
    if not args.db.is_file():
        parser.error(f"Paper library not found at {args.db}")

    try:
        config = LLMConfig()
        counter = PromptTokenCounter(config.model)
        budget = ContextBudget.for_comparison(
            target_context_tokens=args.context_tokens,
            max_completion_tokens=config.max_completion_tokens,
        )
        retriever, titles = load_library_retriever(
            PaperLibrary(args.db),
            TextEmbedder(device=args.device),
            paper_ids,
        )

        client = LLMClient(config)
        try:
            answer = compare_papers(
                question=question,
                retriever=retriever,
                paper_titles=titles,
                llm_client=client,
                count_tokens=counter.count,
                budget=budget,
                top_k=args.top_k,
            )
        finally:
            client.close()
    except (OSError, EOFError, TypeError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Papers selected: {len(titles)}")
    if not answer.answerable:
        print("Answer: Insufficient evidence for the requested comparison.")
        return

    print(f"Answer: {answer.answer}")
    print("\nCitations:")
    for citation in answer.citations:
        chunk = citation.chunk
        print(
            f"\n[{citation.evidence_id}] {titles[chunk.paper_id]} | {chunk.section_name}"
        )
        print(chunk.text)


if __name__ == "__main__":
    main()
