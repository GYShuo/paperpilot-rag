import argparse
import asyncio
from pathlib import Path

from paper_rag.evaluation.evaluation_config import EvaluationConfig
from paper_rag.evaluation.evaluation_pipeline import EvaluationPipeline
from paper_rag.evaluation.qasper_reference import build_question_references
from paper_rag.evaluation.ragas_evaluator import create_ragas_evaluator
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.token_counter import GPTOSSTokenCounter
from paper_rag.pipeline.rag_pipeline import RAGPipeline, RAGResult
from paper_rag.retrieval.embedder import DEFAULT_MODEL_NAME, TextEmbedder
from paper_rag.retrieval.paper_retriever import PaperRetriever, RetrievalMode
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore
from paper_rag.schemas import PaperDocument, QAExample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one end-to-end RAG evaluation sample."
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
    parser.add_argument("--question-id")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if (args.paper_id is None) != (args.question_id is None):
        parser.error("--paper-id and --question-id must be supplied together.")

    return args


def load_evaluation_sample(
    split: str,
    indexed_paper_ids: frozenset[str],
    paper_id: str | None = None,
    question_id: str | None = None,
) -> tuple[QAExample, PaperDocument]:
    """Load a deterministic indexed QA and its source paper."""

    papers_path = Path(f"data/processed/{split}_papers.jsonl")
    qa_path = Path(f"data/processed/{split}_qa.jsonl")
    papers: dict[str, PaperDocument] = {}

    with papers_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            paper = PaperDocument.model_validate_json(line)

            if paper.paper_id in indexed_paper_ids:
                papers[paper.paper_id] = paper

    with qa_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            qa = QAExample.model_validate_json(line)

            if paper_id is not None:
                if qa.paper_id != paper_id or qa.question_id != question_id:
                    continue
            elif qa.paper_id not in indexed_paper_ids:
                continue

            paper = papers.get(qa.paper_id)

            if paper is None:
                if paper_id is not None:
                    raise ValueError(
                        f"Paper is not present in the index: {qa.paper_id}"
                    )
                continue

            try:
                references = build_question_references(qa)
            except ValueError:
                if paper_id is not None:
                    raise
                continue

            if paper_id is None and (
                references.majority_answerable is not True
                or references.ragas_reference is None
            ):
                continue

            return qa, paper

    if paper_id is not None:
        raise ValueError(
            f"Question not found in the requested split: {paper_id}/{question_id}"
        )

    raise ValueError("No indexed question with an eligible RAGAS reference was found.")


def run_rag(
    qa: QAExample,
    retriever: PaperRetriever,
    mode: RetrievalMode,
    config: LLMConfig,
) -> RAGResult:
    """Run the existing RAG pipeline without changing its retrieval strategy."""

    token_counter = GPTOSSTokenCounter(config.model)
    budget = ContextBudget(
        max_completion_tokens=config.max_completion_tokens,
    )
    client = LLMClient(config)

    try:
        pipeline = RAGPipeline(
            retriever=retriever,
            llm_client=client,
            count_tokens=token_counter.count,
            budget=budget,
        )
        return pipeline.answer(
            paper_id=qa.paper_id,
            question=qa.question,
            mode=mode,
        )
    finally:
        client.close()


async def main() -> None:
    args = parse_args()

    # Validate both API configurations before sending any API request.
    llm_config = LLMConfig()
    evaluation_config = EvaluationConfig()

    index_path = Path(f"data/indexes/qasper_{args.split}_windowed_v2")
    store = WindowedIndexStore(index_path)
    embedder = TextEmbedder(
        model_name=DEFAULT_MODEL_NAME,
        device=args.device,
    )
    retriever = PaperRetriever.from_store(
        store=store,
        embedder=embedder,
        show_progress_bar=False,
    )

    if retriever.split != args.split:
        raise ValueError("Loaded index does not match requested dataset split.")

    qa, paper = load_evaluation_sample(
        split=args.split,
        indexed_paper_ids=retriever.paper_ids,
        paper_id=args.paper_id,
        question_id=args.question_id,
    )

    print("========== RAG Evaluation Sample ==========")
    print("Split:", qa.split)
    print("Paper ID:", qa.paper_id)
    print("Question ID:", qa.question_id)
    print("Question:", qa.question)
    print("Retrieval mode:", args.mode)

    async with create_ragas_evaluator(evaluation_config) as ragas_evaluator:
        rag_result = run_rag(
            qa=qa,
            retriever=retriever,
            mode=args.mode,
            config=llm_config,
        )
        evaluation_pipeline = EvaluationPipeline(
            ragas_evaluator=ragas_evaluator,
            evaluation_model=evaluation_config.llm_model,
            evaluation_embedding_model=evaluation_config.embedding_model,
        )
        record = await evaluation_pipeline.evaluate(
            qa=qa,
            paper=paper,
            rag_result=rag_result,
        )

    output = record.to_json(indent=2)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
        print("Evaluation record saved to:", args.output)

    print("\n========== Unified Evaluation Record ==========")
    print(output)


if __name__ == "__main__":
    asyncio.run(main())
