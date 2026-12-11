import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Event
from time import perf_counter
from typing import Any

from paper_rag.generation.answer_parser import (
    AnswerValidationError,
    ValidatedAnswer,
    numeric_values,
    parse_answer,
    parse_claims,
)
from paper_rag.generation.context_packer import ContextBudget, prioritize_lexical_match
from paper_rag.generation.llm_client import (
    GenerationResult,
    LLMClient,
    LLMGenerationError,
)
from paper_rag.generation.prompt_builder import (
    PreparedPrompt,
    prepare_prompt,
    requests_table_evidence,
)
from paper_rag.generation.query_translation import contains_han, english_retrieval_query
from paper_rag.retrieval.hybrid_retriever import RankedChunkLike
from paper_rag.retrieval.paper_retriever import PaperRetriever, RetrievalMode
from paper_rag.retrieval.reranker import CrossEncoderReranker


def _translate_answer(
    question: str, answer: ValidatedAnswer, client: LLMClient
) -> ValidatedAnswer:
    originals = [claim.text for claim in answer.claims] or [answer.answer]
    try:
        result = client.generate_json(
            [
                {
                    "role": "system",
                    "content": (
                        "把 answers 里的每一项改写成简体中文陈述句。"
                        "question 只用于理解上下文。保留原意、数字和单位。"
                        '按原顺序返回 JSON，例如 {"translations":["翻译后的陈述句"]}。'
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"question": question, "answers": originals}, ensure_ascii=False
                    ),
                },
            ]
        )
        translated = result.data.get("translations")
        if not isinstance(translated, list) or len(translated) != len(originals):
            return answer
        if any(
            not isinstance(text, str)
            or not contains_han(text)
            or numeric_values(text) != numeric_values(original)
            for original, text in zip(originals, translated, strict=True)
        ):
            return answer
    except (LLMGenerationError, AnswerValidationError):
        return answer

    claims = tuple(
        replace(claim, text=text.strip())
        for claim, text in zip(answer.claims, translated)
    )
    return replace(
        answer, answer="\n".join(text.strip() for text in translated), claims=claims
    )


@dataclass(frozen=True)
class RAGResult:
    """Complete result of a single evidence-grounded RAG request."""

    paper_id: str
    question: str
    retrieval_mode: RetrievalMode

    ranked_results: tuple[RankedChunkLike, ...]
    prepared_prompt: PreparedPrompt
    generation: GenerationResult
    answer: ValidatedAnswer

    retrieval_seconds: float
    preparation_seconds: float
    total_seconds: float
    retrieval_query: str = ""
    generation_seconds: float = 0.0

    @property
    def prompt_estimate_minus_actual(self) -> int | None:
        actual = self.generation.prompt_tokens

        if actual is None:
            return None

        return self.prepared_prompt.estimated_prompt_tokens - actual

    @property
    def actual_budget_exceeded(self) -> bool | None:
        total_tokens = self.generation.total_tokens

        if total_tokens is None:
            return None

        return total_tokens > self.prepared_prompt.request_token_limit


class RAGPipeline:
    """Coordinate retrieval, prompt construction, generation and validation."""

    def __init__(
        self,
        retriever: PaperRetriever,
        llm_client: LLMClient,
        count_tokens: Callable[[str], int],
        budget: ContextBudget | None = None,
        *,
        reranker: CrossEncoderReranker | None = None,
        rerank_top_n: int = 25,
        reranker_allow_fallback: bool = False,
    ) -> None:
        max_completion_tokens = llm_client.config.max_completion_tokens

        if budget is None:
            budget = ContextBudget(
                max_completion_tokens=max_completion_tokens,
            )

        if budget.max_completion_tokens != max_completion_tokens:
            raise ValueError(
                "Context budget and LLM completion token limits must match."
            )

        if isinstance(rerank_top_n, bool) or not isinstance(rerank_top_n, int) or rerank_top_n <= 0:
            raise ValueError("rerank_top_n must be a positive integer.")

        self.retriever = retriever
        self.llm_client = llm_client
        self.count_tokens = count_tokens
        self.budget = budget
        self.reranker = reranker
        self.rerank_top_n = rerank_top_n
        self.reranker_allow_fallback = reranker_allow_fallback

    def answer(
        self,
        paper_id: str,
        question: str,
        mode: RetrievalMode = "hybrid",
        *,
        cited_claims: bool = False,
        retrieval_question: str | None = None,
        select_evidence: Callable[
            [tuple[RankedChunkLike, ...]], tuple[RankedChunkLike, ...]
        ]
        | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_delta: Callable[[str, bool], None] | None = None,
        cancel_event: Event | None = None,
        use_reranker: bool | None = None,
        reranker: CrossEncoderReranker | None = None,
        rerank_top_n: int | None = None,
        reranker_allow_fallback: bool | None = None,
    ) -> RAGResult:
        """Answer a question using retrieved evidence from one paper."""

        question = question.strip()

        if not question:
            raise ValueError("Question must not be empty.")

        def emit_stage(stage: str) -> None:
            if on_stage is not None:
                on_stage(stage)

        start_time = perf_counter()

        retrieval_start = perf_counter()

        source_query = retrieval_question or question
        if contains_han(source_query):
            emit_stage("翻译查询")
        query = english_retrieval_query(source_query, self.llm_client)
        emit_stage("检索 1 篇论文")
        retrieve_kwargs: dict[str, Any] = {}
        active_reranker = reranker if reranker is not None else self.reranker
        if active_reranker is not None:
            retrieve_kwargs["reranker"] = active_reranker
            retrieve_kwargs["rerank_top_n"] = (
                rerank_top_n if rerank_top_n is not None else self.rerank_top_n
            )
            retrieve_kwargs["reranker_allow_fallback"] = (
                reranker_allow_fallback
                if reranker_allow_fallback is not None
                else self.reranker_allow_fallback
            )
        elif use_reranker is True:
            if rerank_top_n is not None:
                retrieve_kwargs["rerank_top_n"] = rerank_top_n
            if reranker_allow_fallback is not None:
                retrieve_kwargs["reranker_allow_fallback"] = reranker_allow_fallback
        if use_reranker is not None:
            retrieve_kwargs["use_reranker"] = use_reranker

        ranked_results = self.retriever.retrieve(
            paper_id=paper_id,
            question=query,
            mode=mode,
            include_subtables=requests_table_evidence(question),
            **retrieve_kwargs,
        )

        retrieval_seconds = perf_counter() - retrieval_start

        preparation_start = perf_counter()

        if self.retriever.split == "library":
            ranked_results = prioritize_lexical_match(ranked_results)
        if select_evidence is not None:
            ranked_results = select_evidence(ranked_results)
        prepared = prepare_prompt(
            question=question,
            ranked_results=ranked_results,
            count_tokens=self.count_tokens,
            budget=self.budget,
            cited_claims=cited_claims,
        )

        preparation_seconds = perf_counter() - preparation_start

        emit_stage("生成回答")
        gen_start = perf_counter()
        gen_kwargs: dict[str, Any] = {}
        if on_delta is not None:
            gen_kwargs["on_delta"] = lambda delta: on_delta(delta, False)
        if cancel_event is not None:
            gen_kwargs["cancel_event"] = cancel_event
        generation = self.llm_client.generate_json(
            prepared.messages,
            **gen_kwargs,
        )
        generation_seconds = perf_counter() - gen_start

        emit_stage("核对原文引文与数值")
        parse = parse_claims if cited_claims else parse_answer
        answer = parse(
            generation.data,
            prepared.packed_context,
        )

        if (
            cited_claims
            and self.llm_client.config.api_mode == "mlx"
            and answer.answerable
            and contains_han(question)
            and not contains_han(answer.answer)
        ):
            answer = _translate_answer(question, answer, self.llm_client)

        return RAGResult(
            paper_id=paper_id,
            question=question,
            retrieval_mode=mode,
            ranked_results=ranked_results,
            prepared_prompt=prepared,
            generation=generation,
            answer=answer,
            retrieval_seconds=retrieval_seconds,
            preparation_seconds=preparation_seconds,
            total_seconds=perf_counter() - start_time,
            retrieval_query=query,
            generation_seconds=generation_seconds,
        )
