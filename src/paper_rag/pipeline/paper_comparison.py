from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from paper_rag.generation.answer_parser import (
    AnswerValidationError,
    ValidatedAnswer,
    parse_answer,
)
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.prompt_builder import prepare_prompt
from paper_rag.retrieval.windowed_dense_retriever import (
    WindowedDenseRetriever,
    WindowedRetrievalResult,
)


def prioritize_paper_coverage(
    ranked: Sequence[WindowedRetrievalResult],
    top_k: int,
) -> list[WindowedRetrievalResult]:
    """Give each paper's highest-ranked chunk first access to the budget."""
    leaders: dict[str, WindowedRetrievalResult] = {}
    remaining = []

    for hit in ranked:
        paper_id = hit.chunk.paper_id
        if paper_id in leaders:
            remaining.append(hit)
        else:
            leaders[paper_id] = hit

    ordered = [*leaders.values(), *remaining]
    return [
        replace(hit, rank=rank) for rank, hit in enumerate(ordered[:top_k], start=1)
    ]


def compare_papers(
    question: str,
    retriever: WindowedDenseRetriever,
    paper_titles: Mapping[str, str],
    llm_client: LLMClient,
    count_tokens: Callable[[str], int],
    budget: ContextBudget,
    top_k: int = 12,
) -> ValidatedAnswer:
    """Compare selected papers using a validated set of evidence citations."""
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty.")

    required_papers = set(paper_titles)
    if len(required_papers) < 2:
        raise ValueError("Select at least two different papers.")
    if top_k < len(required_papers):
        raise ValueError("Top-k must be at least the number of selected papers.")
    if {chunk.paper_id for chunk in retriever.chunks} != required_papers:
        raise ValueError("The retrieval index does not match the selected papers.")
    if budget.max_completion_tokens != llm_client.config.max_completion_tokens:
        raise ValueError("Context budget and LLM completion token limits must match.")

    ranked = retriever.search(question, top_k=len(retriever.chunks))
    prepared = prepare_prompt(
        question=question,
        ranked_results=prioritize_paper_coverage(ranked, top_k),
        count_tokens=count_tokens,
        budget=budget,
        paper_titles=paper_titles,
    )

    packed = prepared.packed_context
    if {block.chunk.paper_id for block in packed.selected} != required_papers:
        return ValidatedAnswer(answer="unanswerable", answerable=False, citations=())

    generation = llm_client.generate_json(prepared.messages)
    answer = parse_answer(generation.data, packed)

    if (
        answer.answerable
        and {citation.chunk.paper_id for citation in answer.citations}
        != required_papers
    ):
        raise AnswerValidationError("A comparison must cite each selected paper.")

    return answer
