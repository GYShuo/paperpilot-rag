import argparse
import asyncio
import json
import math
from pathlib import Path

from paper_rag.evaluation.batch_evaluation import (
    BatchEvaluationRunner,
    BatchSample,
)
from paper_rag.evaluation.evaluation_config import EvaluationConfig
from paper_rag.evaluation.evaluation_pipeline import EvaluationPipeline
from paper_rag.evaluation.qasper_reference import build_question_references
from paper_rag.evaluation.ragas_evaluator import create_ragas_evaluator
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.token_counter import PromptTokenCounter
from paper_rag.pipeline.rag_pipeline import RAGPipeline
from paper_rag.retrieval.embedder import DEFAULT_MODEL_NAME, TextEmbedder
from paper_rag.retrieval.paper_retriever import PaperRetriever
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore
from paper_rag.schemas import PaperDocument, QAExample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run resumable batch RAG evaluation.")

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
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--delay-seconds", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--failure-output", type=Path)
    parser.add_argument("--summary-output", type=Path)

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")

    if not math.isfinite(args.delay_seconds) or args.delay_seconds < 0:
        parser.error("--delay-seconds must be non-negative and finite.")

    return args


def load_evaluation_samples(
    split: str,
    indexed_paper_ids: frozenset[str],
) -> tuple[list[BatchSample], dict[str, int]]:
    """Load all indexed questions eligible for reference-based evaluation."""

    papers_path = Path(f"data/processed/{split}_papers.jsonl")
    qa_path = Path(f"data/processed/{split}_qa.jsonl")

    if not papers_path.is_file():
        raise FileNotFoundError(papers_path)

    if not qa_path.is_file():
        raise FileNotFoundError(qa_path)

    papers: dict[str, PaperDocument] = {}

    with papers_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            paper = PaperDocument.model_validate_json(line)

            if paper.paper_id in indexed_paper_ids:
                papers[paper.paper_id] = paper

    stats = {
        "total_questions": 0,
        "excluded_without_index": 0,
        "excluded_missing_paper": 0,
        "excluded_invalid_reference": 0,
        "excluded_unanswerable_or_tied": 0,
        "excluded_without_ragas_reference": 0,
    }

    samples: list[BatchSample] = []
    seen_ids: set[tuple[str, str]] = set()

    with qa_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            stats["total_questions"] += 1
            qa = QAExample.model_validate_json(line)

            if qa.paper_id not in indexed_paper_ids:
                stats["excluded_without_index"] += 1
                continue

            paper = papers.get(qa.paper_id)

            if paper is None:
                stats["excluded_missing_paper"] += 1
                continue

            key = (qa.paper_id, qa.question_id)

            if key in seen_ids:
                raise ValueError(f"Duplicate QA identity: {key}")

            seen_ids.add(key)

            try:
                references = build_question_references(qa)
            except ValueError:
                stats["excluded_invalid_reference"] += 1
                continue

            if references.majority_answerable is not True:
                stats["excluded_unanswerable_or_tied"] += 1
                continue

            if references.ragas_reference is None:
                stats["excluded_without_ragas_reference"] += 1
                continue

            samples.append(BatchSample(qa=qa, paper=paper))

    return samples, stats


async def main() -> None:
    args = parse_args()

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
        raise ValueError("Loaded index does not match requested split.")

    samples, stats = load_evaluation_samples(
        split=args.split,
        indexed_paper_ids=retriever.paper_ids,
    )

    print("========== Batch Evaluation Dataset ==========")
    print("Split:", args.split)

    for name, value in stats.items():
        print(f"{name}: {value}")

    print("eligible_questions:", len(samples))

    if args.limit is not None:
        samples = samples[: args.limit]
        print("limited_questions:", len(samples))

    if not samples:
        raise ValueError("No eligible evaluation samples were found.")

    default_output = Path(
        f"storage/metadata/batch_evaluation_{args.split}_{args.mode}.jsonl"
    )

    output_path = args.output or default_output
    failure_path = args.failure_output or output_path.with_suffix(".failures.jsonl")
    summary_path = args.summary_output or output_path.with_suffix(".summary.json")

    runner = BatchEvaluationRunner(
        output_path=output_path,
        failure_path=failure_path,
        summary_path=summary_path,
    )

    token_counter = PromptTokenCounter(llm_config.model)

    budget = ContextBudget(
        max_completion_tokens=llm_config.max_completion_tokens,
    )

    llm_client = LLMClient(llm_config)

    try:
        rag_pipeline = RAGPipeline(
            retriever=retriever,
            llm_client=llm_client,
            count_tokens=token_counter.count,
            budget=budget,
        )

        async with create_ragas_evaluator(evaluation_config) as ragas_evaluator:
            evaluation_pipeline = EvaluationPipeline(
                ragas_evaluator=ragas_evaluator,
                evaluation_model=evaluation_config.llm_model,
                evaluation_embedding_model=evaluation_config.embedding_model,
            )

            async def evaluate_one(sample: BatchSample):
                rag_result = rag_pipeline.answer(
                    paper_id=sample.qa.paper_id,
                    question=sample.qa.question,
                    mode=args.mode,
                )

                return await evaluation_pipeline.evaluate(
                    qa=sample.qa,
                    paper=sample.paper,
                    rag_result=rag_result,
                )

            def report_progress(
                current: int,
                total: int,
                sample: BatchSample,
                status: str,
            ) -> None:
                print(
                    f"[{current}/{total}] "
                    f"{sample.qa.paper_id}/{sample.qa.question_id} "
                    f"| {status}"
                )

            summary = await runner.run(
                samples=samples,
                evaluate_one=evaluate_one,
                split=args.split,
                retrieval_mode=args.mode,
                retry_failed=args.retry_failed,
                delay_seconds=args.delay_seconds,
                progress_callback=report_progress,
            )

    finally:
        llm_client.close()

    print("\n========== Batch Evaluation Summary ==========")
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    print("\nResults:", output_path)
    print("Failures:", failure_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    asyncio.run(main())
