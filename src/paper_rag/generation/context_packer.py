from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from paper_rag.retrieval.hybrid_retriever import HybridRetrievalResult, RankedChunkLike
from paper_rag.schemas import SentenceTokenChunk

COMPARISON_CONTEXT_TOKENS = 3840


@dataclass(frozen=True)
class ContextBudget:
    target_context_tokens: int = 2048
    request_token_limit: int = 4096
    prompt_reserve_tokens: int = 512
    max_completion_tokens: int = 1536

    def __post_init__(self) -> None:
        values = (
            self.target_context_tokens,
            self.request_token_limit,
            self.prompt_reserve_tokens,
            self.max_completion_tokens,
        )

        if any(type(value) is not int or value <= 0 for value in values):
            raise ValueError("Token budget values must be positive integers.")

        if self.effective_context_tokens <= 0:
            raise ValueError("No token budget remains for context.")

    @classmethod
    def for_comparison(
        cls,
        max_completion_tokens: int,
        target_context_tokens: int = COMPARISON_CONTEXT_TOKENS,
    ) -> "ContextBudget":
        return cls(
            target_context_tokens=target_context_tokens,
            request_token_limit=5888,
            max_completion_tokens=max_completion_tokens,
        )

    @property
    def effective_context_tokens(self) -> int:
        available = (
            self.request_token_limit
            - self.prompt_reserve_tokens
            - self.max_completion_tokens
        )
        return min(self.target_context_tokens, available)


@dataclass(frozen=True)
class EvidenceBlock:
    evidence_id: str
    retrieval_rank: int
    score: float
    chunk: SentenceTokenChunk
    paper_title: str | None = None

    def render(self) -> str:
        label = f"Section: {self.chunk.section_name}"
        if self.paper_title is not None:
            label = f"Paper: {self.paper_title} | {label}"
        if self.chunk.kind == "table":
            label += " | Table row (column: value)"
        if self.chunk.ocr:
            label += " | OCR transcription"
        return f"[{self.evidence_id}] {label}\n{self.chunk.text}"


@dataclass(frozen=True)
class PackedContext:
    selected: tuple[EvidenceBlock, ...]
    text: str
    token_count: int
    budget: int
    candidate_count: int
    oversized_candidates: int

    @property
    def skipped_candidates(self) -> int:
        return self.candidate_count - len(self.selected)

    @property
    def citation_map(self) -> dict[str, EvidenceBlock]:
        return {block.evidence_id: block for block in self.selected}


def prioritize_lexical_match(
    ranked: tuple[RankedChunkLike, ...],
) -> tuple[RankedChunkLike, ...]:
    """Reserve the second position for the strongest BM25 match in a Hybrid ranking."""
    for index, hit in enumerate(ranked[2:], start=2):
        if isinstance(hit, HybridRetrievalResult) and hit.bm25_rank == 1:
            promoted = (hit, *ranked[1:index])
            adjusted = tuple(
                replace(item, rank=rank) for rank, item in enumerate(promoted, start=2)
            )
            return (ranked[0], *adjusted, *ranked[index + 1 :])
    return ranked


def pack_context(
    ranked_results: Sequence[RankedChunkLike],
    count_tokens: Callable[[str], int],
    budget: ContextBudget,
    *,
    paper_titles: Mapping[str, str] | None = None,
) -> PackedContext:
    """Pack complete V2 parent chunks under the evidence token budget."""
    limit = budget.effective_context_tokens
    selected: list[EvidenceBlock] = []
    context_text = ""
    context_tokens = 0
    oversized_candidates = 0
    seen_ids: set[str] = set()
    source: tuple[str, str] | None = None

    for expected_rank, result in enumerate(ranked_results, start=1):
        chunk = result.chunk

        if not isinstance(chunk, SentenceTokenChunk):
            raise TypeError("Context packing requires V2 parent chunks.")

        if result.rank != expected_rank:
            raise ValueError("Retrieval ranks must be consecutive and ordered.")

        if not chunk.chunk_id.strip() or not chunk.text.strip():
            raise ValueError("Chunk ID and text must not be empty.")

        if chunk.chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk ID: {chunk.chunk_id}")

        seen_ids.add(chunk.chunk_id)
        current_source = (chunk.paper_id, chunk.split)

        if source is None:
            source = current_source
        elif chunk.split != source[1] or (
            paper_titles is None and chunk.paper_id != source[0]
        ):
            raise ValueError("Chunks must belong to the same paper and split.")

        title = None
        if paper_titles is not None:
            if chunk.paper_id not in paper_titles:
                raise ValueError(f"Chunk is outside the paper scope: {chunk.paper_id}")
            title = paper_titles[chunk.paper_id]

        block = EvidenceBlock(
            evidence_id=f"E{len(selected) + 1}",
            retrieval_rank=result.rank,
            score=result.score,
            chunk=chunk,
            paper_title=title,
        )

        block_text = block.render()
        candidate_text = (
            f"{context_text}\n\n{block_text}" if context_text else block_text
        )
        candidate_tokens = count_tokens(candidate_text)

        if candidate_tokens > limit:
            if count_tokens(block_text) > limit:
                oversized_candidates += 1
            continue

        selected.append(block)
        context_text = candidate_text
        context_tokens = candidate_tokens

    return PackedContext(
        selected=tuple(selected),
        text=context_text,
        token_count=context_tokens,
        budget=limit,
        candidate_count=len(ranked_results),
        oversized_candidates=oversized_candidates,
    )
