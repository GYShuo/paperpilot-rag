import argparse
from pathlib import Path

from paper_rag.generation.config import LLMConfig
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.token_counter import PromptTokenCounter
from paper_rag.pipeline.rag_pipeline import RAGPipeline, RAGResult
from paper_rag.retrieval.embedder import DEFAULT_MODEL_NAME, TextEmbedder
from paper_rag.retrieval.paper_retriever import PaperRetriever
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore
from paper_rag.schemas import QAExample


def select_demo_question(
    split: str,
    paper_ids: frozenset[str],
) -> QAExample:
    """Select a real question whose paper is present in the V2 index."""

    qa_path = Path(f"data/processed/{split}_qa.jsonl")

    with qa_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            qa = QAExample.model_validate_json(line)

            if qa.paper_id in paper_ids and qa.question.strip():
                return qa

    raise ValueError("No indexed question was found.")


def print_result(result: RAGResult) -> None:
    packed = result.prepared_prompt.packed_context
    generation = result.generation

    print("\n========== Retrieval ==========")

    print("Mode:", result.retrieval_mode)
    print("Candidates:", len(result.ranked_results))

    print("\nTop 5 retrieved parent chunks:")

    for item in result.ranked_results[:5]:
        print(
            f"Rank {item.rank} | "
            f"Score: {item.score:.6f} | "
            f"Section: {item.chunk.section_name} | "
            f"Chunk: {item.chunk.chunk_id}"
        )

    print("\n========== Packed Context ==========")

    print("Selected chunks:", len(packed.selected))
    print("Skipped candidates:", packed.skipped_candidates)
    print("Context tokens:", packed.token_count)
    print("Context budget:", packed.budget)

    print("\nSelected evidence:")

    for block in packed.selected:
        print(
            f"{block.evidence_id} | "
            f"Rank: {block.retrieval_rank} | "
            f"Section: {block.chunk.section_name}"
        )

    print("\n========== Raw LLM Response ==========")
    print(generation.raw_text)

    print("\n========== Validated Answer ==========")
    print("Answer:", result.answer.answer)
    print("Answerable:", result.answer.answerable)
    print("Citation IDs:", list(result.answer.citation_ids))

    print("\n========== Citation Sources ==========")

    for citation in result.answer.citations:
        print("Evidence ID:", citation.evidence_id)
        print("Chunk ID:", citation.chunk.chunk_id)
        print("Section:", citation.chunk.section_name)
        print("Retrieval rank:", citation.retrieval_rank)
        print("Text:", citation.chunk.text)

        for span in citation.chunk.spans:
            print(
                f"Paragraph {span.paragraph_index}, "
                f"characters [{span.start_char}, {span.end_char})"
            )

        print()

    print("========== Token Statistics ==========")

    print(
        "Estimated prompt tokens:",
        result.prepared_prompt.estimated_prompt_tokens,
    )
    print("Actual prompt tokens:", generation.prompt_tokens)
    print("Completion tokens:", generation.completion_tokens)
    print("Total tokens:", generation.total_tokens)
    print(
        "Prompt estimate minus actual:",
        result.prompt_estimate_minus_actual,
    )
    print("Actual budget exceeded:", result.actual_budget_exceeded)

    print("\n========== Latency Statistics ==========")

    print(f"Retrieval: {result.retrieval_seconds:.3f} seconds")
    print(f"Preparation: {result.preparation_seconds:.3f} seconds")
    print(f"Generation: {generation.latency_seconds:.3f} seconds")
    print(f"Total: {result.total_seconds:.3f} seconds")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run evidence-grounded RAG over a QASPER paper.",
    )

    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        default="validation",
    )
    parser.add_argument(
        "--mode",
        choices=("dense", "bm25", "hybrid"),
        default="hybrid",
    )
    parser.add_argument("--paper-id")
    parser.add_argument("--question")
    parser.add_argument("--device", default="cpu")

    args = parser.parse_args()

    if (args.paper_id is None) != (args.question is None):
        parser.error("--paper-id and --question must be supplied together.")

    config = LLMConfig()

    index_dir = Path(f"data/indexes/qasper_{args.split}_windowed_v2")

    store = WindowedIndexStore(index_dir)

    print("========== Loading Embedding Model ==========")

    embedder = TextEmbedder(
        model_name=DEFAULT_MODEL_NAME,
        device=args.device,
    )

    print("\n========== Loading V2 Retrieval Index ==========")

    retriever = PaperRetriever.from_store(
        store=store,
        embedder=embedder,
    )

    if retriever.split != args.split:
        raise ValueError("Loaded index does not match requested dataset split.")

    print("Indexed papers:", len(retriever.paper_ids))

    if args.paper_id is None:
        qa = select_demo_question(args.split, retriever.paper_ids)

        paper_id = qa.paper_id
        question = qa.question

        print("\nQuestion ID:", qa.question_id)

    else:
        paper_id = args.paper_id
        question = args.question

    print("\n========== Question ==========")
    print("Paper ID:", paper_id)
    print("Question:", question)
    print("Model:", config.model)

    counter = PromptTokenCounter(config.model)

    budget = ContextBudget(
        max_completion_tokens=config.max_completion_tokens,
    )

    client = LLMClient(config)

    try:
        pipeline = RAGPipeline(
            retriever=retriever,
            llm_client=client,
            count_tokens=counter.count,
            budget=budget,
        )

        result = pipeline.answer(
            paper_id=paper_id,
            question=question,
            mode=args.mode,
        )

        print_result(result)

    finally:
        client.close()


if __name__ == "__main__":
    main()
