from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import cache
from heapq import merge
from itertools import islice

from paper_rag.generation.answer_parser import (
    AnswerValidationError,
    NumericEvidenceError,
    ValidatedAnswer,
    numeric_values,
    parse_answer,
    parse_claims,
)
from paper_rag.generation.comparison_arithmetic import (
    parse_arithmetic,
    requested_arithmetic,
)
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.prompt_builder import (
    PreparedPrompt,
    prepare_prompt,
    requests_table_evidence,
)
from paper_rag.generation.query_translation import contains_han, english_retrieval_query
from paper_rag.pipeline.question_scope import comparison_search_question
from paper_rag.retrieval.hybrid_retriever import RankedChunkLike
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

    operations = requested_arithmetic(question) if cited_claims else ()
    if operations and len(required_papers) != 2:
        note = (
            "请选两篇论文，写明要比较的同一指标。"
            if contains_han(question)
            else "Select two papers and specify the same measure to compare."
        )
        return ValidatedAnswer("unanswerable", False, (), comparison_note=note)

    search_question = comparison_search_question(question, list(paper_titles.values()))
    query = english_retrieval_query(search_question, llm_client, comparison=True)
    paper_retriever = PaperRetriever(
        chunks=retriever.chunks,
        windows=retriever.windows,
        embeddings=retriever.embeddings,
        encode_query=cache(retriever.embedder.encode_query),
    )
    include_subtables = requests_table_evidence(question)
    paper_rankings = [
        paper_retriever.retrieve(paper_id, query, include_subtables=include_subtables)
        for paper_id in paper_titles
    ]
    # Give every paper's best Hybrid matches a turn before taking deeper results.
    ranked = merge(*paper_rankings, key=lambda hit: hit.rank)
    candidates = [
        replace(hit, rank=rank)
        for rank, hit in enumerate(islice(ranked, top_k), start=1)
    ]

    def prepare_comparison(
        ranked_results: Sequence[RankedChunkLike],
        context_budget: ContextBudget = budget,
        *,
        prioritize_numeric_evidence: bool = False,
    ) -> PreparedPrompt:
        return prepare_prompt(
            question=question,
            ranked_results=ranked_results,
            count_tokens=count_tokens,
            budget=context_budget,
            paper_titles=paper_titles,
            cited_claims=cited_claims,
            prioritize_numeric_evidence=prioritize_numeric_evidence,
            comparison_operands=bool(operations),
        )

    prepared = prepare_comparison(candidates)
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

    def covers_all_papers(result: ValidatedAnswer) -> bool:
        return {
            citation.chunk.paper_id for citation in result.citations
        } == required_papers

    generation = llm_client.generate_json(prepared.messages)
    if operations:
        return parse_arithmetic(
            generation.data, packed, tuple(paper_titles), operations, question
        )
    parse = parse_claims if cited_claims else parse_answer
    local_claims = cited_claims and llm_client.config.api_mode == "mlx"
    try:
        answer = parse(generation.data, packed)
    except NumericEvidenceError:
        if not local_claims:
            raise
        numeric_budget = replace(
            budget,
            target_context_tokens=max(budget.target_context_tokens, 6144),
            request_token_limit=max(budget.request_token_limit, 8192),
        )
        retry = prepare_comparison(
            candidates, numeric_budget, prioritize_numeric_evidence=True
        )
        generation = llm_client.generate_json(retry.messages)
        answer = parse(generation.data, retry.packed_context)
        if answer.answerable and not covers_all_papers(answer):
            raise AnswerValidationError(
                "A comparison must cite each selected paper."
            ) from None
        return answer

    if not answer.answerable or covers_all_papers(answer):
        return answer

    # A small local model can omit a paper when the prompt has many passages.
    # Retry with the highest-ranked passages, then ask for exact quotes if needed.
    focus_size = 2 * len(paper_titles)
    if local_claims and len(candidates) > focus_size:
        priorities = (False, True) if numeric_values(answer.answer) else (False,)
        for prioritize_numeric_evidence in priorities:
            focused_prompt = prepare_comparison(
                candidates[:focus_size],
                prioritize_numeric_evidence=prioritize_numeric_evidence,
            )
            focused = focused_prompt.packed_context
            if (
                focused.text != packed.text
                and {block.chunk.paper_id for block in focused.selected}
                == required_papers
            ):
                generation = llm_client.generate_json(focused_prompt.messages)
                revised = parse(generation.data, focused)
                if covers_all_papers(revised):
                    return revised

    raise AnswerValidationError("A comparison must cite each selected paper.")
