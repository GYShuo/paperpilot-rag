import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import cache
from heapq import merge
from itertools import islice
from threading import Event
from time import perf_counter
from typing import Any

from paper_rag.generation.answer_parser import (
    AnswerValidationError,
    NumericEvidenceError,
    ValidatedAnswer,
    combine_cited_answers,
    numeric_values,
    parse_answer,
    parse_claims,
)
from paper_rag.generation.comparison_arithmetic import (
    parse_arithmetic,
    requested_arithmetic,
)
from paper_rag.generation.context_packer import ContextBudget, PackedContext
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.prompt_builder import (
    PreparedPrompt,
    prepare_prompt,
    requests_table_evidence,
)
from paper_rag.generation.query_translation import contains_han, english_retrieval_query
from paper_rag.pipeline.question_scope import comparison_search_question
from paper_rag.pipeline.rag_pipeline import RAGPipeline
from paper_rag.retrieval.hybrid_retriever import RankedChunkLike
from paper_rag.retrieval.paper_retriever import PaperRetriever
from paper_rag.retrieval.reranker import CrossEncoderReranker
from paper_rag.retrieval.windowed_dense_retriever import WindowedDenseRetriever

_SEPARATE_PAPERS = re.compile(
    r"分别|分別|各有|各自|各篇|每篇|\b(?:each|per)\s+(?:paper|study)\b", re.IGNORECASE
)
_PAPER_SCOPE = re.compile(
    r"(?:两|兩|每|各|所选|所選)篇(?:论文|論文)的?|分别|分別|各(?=有)|"
    r"\b(?:in\s+|for\s+)?(?:each|per)\s+(?:paper|study)\b\s*,?",
    re.IGNORECASE,
)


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
    on_stage: Callable[[str], None] | None = None,
    on_delta: Callable[[str, bool], None] | None = None,
    on_trace: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: Event | None = None,
    reranker: CrossEncoderReranker | None = None,
    rerank_top_n: int = 25,
    reranker_allow_fallback: bool = False,
) -> ValidatedAnswer:
    """Compare selected papers using a validated set of evidence citations."""
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty.")

    def emit_stage(stage: str) -> None:
        if on_stage is not None:
            on_stage(stage)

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
    if contains_han(search_question):
        emit_stage("翻译查询")
    retrieval_start = perf_counter()
    query = english_retrieval_query(search_question, llm_client, comparison=True)
    emit_stage(f"检索 {len(paper_titles)} 篇论文")
    paper_retriever = PaperRetriever(
        chunks=retriever.chunks,
        windows=retriever.windows,
        embeddings=retriever.embeddings,
        encode_query=cache(retriever.embedder.encode_query),
        reranker=reranker,
        rerank_top_n=rerank_top_n,
        reranker_allow_fallback=reranker_allow_fallback,
    )
    include_subtables = requests_table_evidence(question)
    paper_rankings = [
        paper_retriever.retrieve(paper_id, query, include_subtables=include_subtables)
        for paper_id in paper_titles
    ]
    retrieval_seconds = perf_counter() - retrieval_start
    # Give every paper's best Hybrid matches a turn before taking deeper results.
    ranked = merge(*paper_rankings, key=lambda hit: hit.rank)
    candidates = [
        replace(hit, rank=rank)
        for rank, hit in enumerate(islice(ranked, top_k), start=1)
    ]

    def _emit_trace(
        active_packed,
        active_gen,
        gen_seconds: float,
        *,
        active_query: str = query,
        active_candidates: Sequence[RankedChunkLike] = candidates,
    ) -> None:
        if on_trace is None:
            return
        on_trace(
            {
                "mode": "comparison",
                "translated_query": active_query,
                "candidates": list(active_candidates),
                "packed_context": active_packed,
                "prompt_tokens": getattr(active_gen, "prompt_tokens", None),
                "completion_tokens": getattr(active_gen, "completion_tokens", None),
                "total_tokens": getattr(active_gen, "total_tokens", None),
                "retrieval_seconds": retrieval_seconds,
                "generation_seconds": gen_seconds,
            }
        )

    def _call_generate(messages):
        gen_kwargs: dict[str, Any] = {}
        if on_delta is not None:
            gen_kwargs["on_delta"] = lambda delta: on_delta(delta, False)
        if cancel_event is not None:
            gen_kwargs["cancel_event"] = cancel_event
        t0 = perf_counter()
        result = llm_client.generate_json(messages, **gen_kwargs)
        return result, perf_counter() - t0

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
        _emit_trace(packed, None, 0.0)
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

    emit_stage("生成回答")
    generation, generation_seconds = _call_generate(prepared.messages)
    if operations:
        emit_stage("核对原文引文与数值")
        parsed_arith = parse_arithmetic(
            generation.data, packed, tuple(paper_titles), operations, question
        )
        _emit_trace(packed, generation, generation_seconds)
        return parsed_arith
    parse = parse_claims if cited_claims else parse_answer
    local_claims = cited_claims and llm_client.config.api_mode == "mlx"
    recheck_per_paper = (
        local_claims and len(paper_titles) == 2 and _SEPARATE_PAPERS.search(question)
    )

    def recheck() -> ValidatedAnswer:
        if on_delta is not None:
            on_delta("", True)
        single_question = (
            _PAPER_SCOPE.sub("", search_question).strip() or search_question
        )
        if contains_han(single_question):
            emit_stage("翻译查询")
        single_query = english_retrieval_query(single_question, llm_client)
        pipeline = RAGPipeline(paper_retriever, llm_client, count_tokens)
        sub_results = []
        parts = []
        for idx, (paper_id, title) in enumerate(paper_titles.items()):
            if idx > 0 and on_delta is not None:
                on_delta("\n", False)
            sub_res = pipeline.answer(
                paper_id,
                single_question,
                retrieval_question=single_query,
                cited_claims=True,
                on_stage=on_stage,
                on_delta=on_delta,
                cancel_event=cancel_event,
            )
            sub_results.append(sub_res)
            parts.append((f"{title} · ", sub_res.answer))
        combined_ans = combine_cited_answers(parts)
        if on_trace is not None:
            _emit_trace(
                packed,
                generation,
                sum(r.generation_seconds for r in sub_results),
                active_query=single_query,
            )
        return combined_ans

    def recheck_merged_claims(
        result: ValidatedAnswer,
        active_packed: PackedContext,
        active_gen,
        active_gen_seconds: float,
    ) -> ValidatedAnswer:
        if not (
            recheck_per_paper and result.answerable and numeric_values(result.answer)
        ):
            _emit_trace(active_packed, active_gen, active_gen_seconds)
            return result
        single_paper_claims = set()
        for claim in result.claims:
            sources = {excerpt.evidence.chunk.paper_id for excerpt in claim.citations}
            if len(sources) == 1:
                single_paper_claims.update(sources)
        if single_paper_claims == required_papers:
            _emit_trace(active_packed, active_gen, active_gen_seconds)
            return result
        return recheck()

    try:
        emit_stage("核对原文引文与数值")
        answer = parse(generation.data, packed)
    except NumericEvidenceError:
        if not local_claims:
            raise
        if on_delta is not None:
            on_delta("", True)
        numeric_budget = replace(
            budget,
            target_context_tokens=max(budget.target_context_tokens, 6144),
            request_token_limit=max(budget.request_token_limit, 8192),
        )
        retry = prepare_comparison(
            candidates, numeric_budget, prioritize_numeric_evidence=True
        )
        emit_stage("生成回答")
        generation, generation_seconds = _call_generate(retry.messages)
        try:
            emit_stage("核对原文引文与数值")
            answer = parse(generation.data, retry.packed_context)
        except NumericEvidenceError:
            if recheck_per_paper:
                return recheck()
            raise
        if answer.answerable and not covers_all_papers(answer):
            if recheck_per_paper:
                return recheck()
            raise AnswerValidationError(
                "A comparison must cite each selected paper."
            ) from None
        return recheck_merged_claims(
            answer, retry.packed_context, generation, generation_seconds
        )

    if not answer.answerable or covers_all_papers(answer):
        return recheck_merged_claims(answer, packed, generation, generation_seconds)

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
                if on_delta is not None:
                    on_delta("", True)
                emit_stage("生成回答")
                generation, generation_seconds = _call_generate(focused_prompt.messages)
                try:
                    emit_stage("核对原文引文与数值")
                    revised = parse(generation.data, focused)
                except NumericEvidenceError:
                    if recheck_per_paper:
                        return recheck()
                    raise
                if covers_all_papers(revised):
                    return recheck_merged_claims(
                        revised, focused, generation, generation_seconds
                    )

    if recheck_per_paper and numeric_values(answer.answer):
        return recheck()
    raise AnswerValidationError("A comparison must cite each selected paper.")
