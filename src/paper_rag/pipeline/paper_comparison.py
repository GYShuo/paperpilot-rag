from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import cache
from heapq import merge
from itertools import islice

from paper_rag.generation.answer_parser import (
    AnswerValidationError,
    ValidatedAnswer,
    parse_answer,
    parse_claims,
)
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.prompt_builder import prepare_prompt
from paper_rag.generation.query_translation import english_retrieval_query
from paper_rag.retrieval.paper_retriever import PaperRetriever
from paper_rag.retrieval.windowed_dense_retriever import WindowedDenseRetriever


def compare_papers(
    question: str,
    retriever: WindowedDenseRetriever,
    paper_titles: Mapping[str, str],
    llm_client: LLMClient,
    count_tokens: Callable[[str], int],
    budget: ContextBudget,
    top_k: int = 12,
    *,
    cited_claims: bool = False,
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
    if retriever.embeddings is None:
        raise ValueError("The comparison index has no embeddings.")
    if budget.max_completion_tokens != llm_client.config.max_completion_tokens:
        raise ValueError("Context budget and LLM completion token limits must match.")

    query = english_retrieval_query(question, llm_client, comparison=True)
    paper_retriever = PaperRetriever(
        chunks=retriever.chunks,
        windows=retriever.windows,
        embeddings=retriever.embeddings,
        encode_query=cache(retriever.embedder.encode_query),
    )
    paper_rankings = [
        paper_retriever.retrieve(paper_id, query) for paper_id in paper_titles
    ]
    # Give every paper's best Hybrid matches a turn before taking deeper results.
    ranked = merge(*paper_rankings, key=lambda hit: hit.rank)
    candidates = [
        replace(hit, rank=rank)
        for rank, hit in enumerate(islice(ranked, top_k), start=1)
    ]
    prepared = prepare_prompt(
        question=question,
        ranked_results=candidates,
        count_tokens=count_tokens,
        budget=budget,
        paper_titles=paper_titles,
        cited_claims=cited_claims,
    )

    packed = prepared.packed_context
    covered_papers = {block.chunk.paper_id for block in packed.selected}
    missing = tuple(
        paper_id for paper_id in paper_titles if paper_id not in covered_papers
    )
    if missing:
        return ValidatedAnswer(
            answer="unanswerable",
            answerable=False,
            citations=(),
            missing_paper_ids=missing,
        )

    generation = llm_client.generate_json(prepared.messages)
    parse = parse_claims if cited_claims else parse_answer
    answer = parse(generation.data, packed)

    if (
        answer.answerable
        and {citation.chunk.paper_id for citation in answer.citations}
        != required_papers
    ):
        raise AnswerValidationError("A comparison must cite each selected paper.")

    return answer
