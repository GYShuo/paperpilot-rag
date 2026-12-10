import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from evaluate_retrieval_token_budget import load_questions
from tqdm import tqdm

from paper_rag.evaluation.retrieval_evaluator import (
    first_union_hit_rank,
    summarize_ranks,
    union_evidence_coverage,
)
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.prompt_builder import prepare_prompt
from paper_rag.generation.token_counter import GPTOSSTokenCounter
from paper_rag.retrieval.config import RetrievalConfig, resolve_embed_model_name
from paper_rag.retrieval.embedder import TextEmbedder
from paper_rag.retrieval.paper_retriever import PaperRetriever, RetrievalMode
from paper_rag.retrieval.reranker import CrossEncoderReranker
from paper_rag.retrieval.windowed_index_store import WindowedIndexStore

MODES: tuple[RetrievalMode, ...] = ("dense", "bm25", "hybrid")
THRESHOLD = 0.5
TOP_K = 10


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate V2 retrieval on a QASPER split."
    )
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--reranker-model", default=None)
    parser.add_argument("--reranker-top-n", type=int, default=25)
    parser.add_argument(
        "--rerank-modes",
        nargs="+",
        choices=("dense", "bm25", "hybrid", "hybrid_rerank"),
        default=None,
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.reranker_top_n <= 0:
        parser.error("--reranker-top-n must be positive.")

    output = args.report or Path(
        f"storage/metadata/qasper_{args.split}_retrieval_v2.report.json"
    )
    if output.exists():
        parser.error(f"Report already exists: {output}")

    if args.rerank_modes is not None:
        modes = tuple(dict.fromkeys(args.rerank_modes))
    elif args.reranker_model:
        modes = ("hybrid", "hybrid_rerank")
    else:
        modes = MODES

    index_dir = args.index_dir or Path(f"data/indexes/qasper_{args.split}_windowed_v2")
    embedding_model = resolve_embed_model_name(args.embedding_model)
    store = WindowedIndexStore(index_dir)
    embedder = TextEmbedder(model_name=embedding_model, device=args.device)
    retriever = PaperRetriever.from_store(store, embedder, show_progress_bar=False)
    if retriever.split != args.split:
        parser.error("The retrieval index does not match the requested split.")

    reranker = None
    reranker_model = None
    if "hybrid_rerank" in modes:
        reranker_model = args.reranker_model or RetrievalConfig().reranker_model
        reranker = CrossEncoderReranker(model_name=reranker_model, device=args.device)

    questions, stats = load_questions(args.split)
    counter = GPTOSSTokenCounter("openai/gpt-oss-120b")
    budget = ContextBudget()
    records = defaultdict(list)
    skipped = 0
    for question in tqdm(questions, desc="Evaluating retrieval"):
        paper_id = question["paper_id"]
        if paper_id not in retriever.paper_ids:
            skipped += 1
            continue
        locations = question["locations"]
        for mode in modes:
            if mode == "hybrid_rerank":
                ranked = retriever.retrieve(
                    paper_id,
                    question["question"],
                    mode="hybrid",
                    use_reranker=True,
                    reranker=reranker,
                    rerank_top_n=args.reranker_top_n,
                )
            elif mode == "hybrid":
                ranked = retriever.retrieve(
                    paper_id,
                    question["question"],
                    mode="hybrid",
                    use_reranker=False,
                )
            else:
                ranked = retriever.retrieve(paper_id, question["question"], mode=mode)
            candidates = [hit.chunk for hit in ranked[:TOP_K]]
            rank = first_union_hit_rank(candidates, locations, threshold=THRESHOLD)
            packed = prepare_prompt(
                question["question"], ranked, counter.count, budget
            ).packed_context
            context_chunks = [block.chunk for block in packed.selected]
            coverage = max(
                union_evidence_coverage(context_chunks, location)
                for location in locations
            )
            records[mode].append((rank, coverage >= THRESHOLD, packed.token_count))

    if not records:
        parser.error("No QASPER questions with indexed evidence were evaluated.")
    report = {
        "split": args.split,
        "index_dir": str(index_dir),
        "embedding_model": embedder.model_name,
        "reranker_model": reranker.model_name if reranker is not None else None,
        "reranker_top_n": args.reranker_top_n if reranker is not None else None,
        "context_budget": budget.target_context_tokens,
        "evidence_coverage_threshold": THRESHOLD,
        "top_k": TOP_K,
        "question_counts": {**stats, "without_index": skipped},
        "modes": {
            mode: {
                "questions": len(rows),
                "raw_union": summarize_ranks(
                    [row[0] for row in rows], ks=(1, 5, TOP_K)
                ),
                "packed_context_hit_rate": mean(row[1] for row in rows),
                "mean_evidence_tokens": mean(row[2] for row in rows),
            }
            for mode, rows in records.items()
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps(report["modes"], indent=2), flush=True)
    print(f"Report: {output}", flush=True)


if __name__ == "__main__":
    main()
