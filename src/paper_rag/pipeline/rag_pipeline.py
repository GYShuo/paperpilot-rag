from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

from paper_rag.generation.answer_parser import (
    ValidatedAnswer,
    parse_answer,
    parse_claims,
)
from paper_rag.generation.context_packer import ContextBudget, prioritize_lexical_match
from paper_rag.generation.llm_client import GenerationResult, LLMClient
from paper_rag.generation.prompt_builder import PreparedPrompt, prepare_prompt
from paper_rag.generation.query_translation import english_retrieval_query
from paper_rag.retrieval.hybrid_retriever import RankedChunkLike
from paper_rag.retrieval.paper_retriever import PaperRetriever, RetrievalMode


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

        self.retriever = retriever
        self.llm_client = llm_client
        self.count_tokens = count_tokens
        self.budget = budget

    def answer(
        self,
        paper_id: str,
        question: str,
        mode: RetrievalMode = "hybrid",
        *,
        cited_claims: bool = False,
    ) -> RAGResult:
        """Answer a question using retrieved evidence from one paper."""

        question = question.strip()

        if not question:
            raise ValueError("Question must not be empty.")

        start_time = perf_counter()

        retrieval_start = perf_counter()

        query = english_retrieval_query(question, self.llm_client)
        ranked_results = self.retriever.retrieve(
            paper_id=paper_id,
            question=query,
            mode=mode,
        )

        retrieval_seconds = perf_counter() - retrieval_start

        preparation_start = perf_counter()

        if self.retriever.split == "library":
            ranked_results = prioritize_lexical_match(ranked_results)
        prepared = prepare_prompt(
            question=question,
            ranked_results=ranked_results,
            count_tokens=self.count_tokens,
            budget=self.budget,
            cited_claims=cited_claims,
        )

        preparation_seconds = perf_counter() - preparation_start

        generation = self.llm_client.generate_json(
            prepared.messages,
        )

        parse = parse_claims if cited_claims else parse_answer
        answer = parse(
            generation.data,
            prepared.packed_context,
        )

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
        )
