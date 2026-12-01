from paper_rag.generation.answer_parser import parse_answer
from paper_rag.generation.config import LLMConfig
from paper_rag.generation.context_packer import ContextBudget
from paper_rag.generation.llm_client import LLMClient
from paper_rag.generation.prompt_builder import prepare_prompt
from paper_rag.generation.token_counter import GPTOSSTokenCounter
from paper_rag.retrieval.bm25_retriever import BM25RetrievalResult
from paper_rag.schemas import ChunkSpan, SentenceTokenChunk


def make_ranked(
    rank: int,
    section_name: str,
    text: str,
) -> BM25RetrievalResult:
    chunk = SentenceTokenChunk(
        chunk_id=f"demo-chunk-{rank}",
        paper_id="synthetic-demo-paper",
        split="demo",
        section_index=rank - 1,
        section_name=section_name,
        text=text,
        spans=[
            ChunkSpan(
                paragraph_index=0,
                start_char=0,
                end_char=len(text),
                chunk_start=0,
                chunk_end=len(text),
            )
        ],
        token_count=99,
        sentence_count=1,
    )

    return BM25RetrievalResult(
        rank=rank,
        score=1.0 / rank,
        chunk=chunk,
    )


def main() -> None:
    config = LLMConfig()
    counter = GPTOSSTokenCounter(config.model)

    budget = ContextBudget(
        max_completion_tokens=config.max_completion_tokens,
    )

    question = "Which optimizer was used to train the model?"

    ranked_results = [
        make_ranked(
            1,
            "Methods",
            "We trained the model using the Adam optimizer "
            "with a learning rate of 0.0001.",
        ),
        make_ranked(
            2,
            "Experiments",
            "The model was evaluated on three benchmark datasets.",
        ),
    ]

    prepared = prepare_prompt(
        question=question,
        ranked_results=ranked_results,
        count_tokens=counter.count,
        budget=budget,
    )

    print("========== Question ==========")
    print(question)

    print("\n========== Packed Context ==========")
    print(prepared.packed_context.text)

    print("\n========== Local Token Estimate ==========")
    print("Context tokens:", prepared.packed_context.token_count)
    print("Estimated prompt tokens:", prepared.estimated_prompt_tokens)
    print("Estimated total tokens:", prepared.estimated_total_tokens)
    print("Request token limit:", prepared.request_token_limit)

    client = LLMClient(config)

    try:
        generation = client.generate_json(prepared.messages)

        print("\n========== Raw LLM Response ==========")
        print(generation.raw_text)

        answer = parse_answer(
            generation.data,
            prepared.packed_context,
        )

        print("\n========== Validated Answer ==========")
        print("Answer:", answer.answer)
        print("Answerable:", answer.answerable)
        print("Citation IDs:", list(answer.citation_ids))

        print("\n========== Citation Sources ==========")

        for citation in answer.citations:
            print("Evidence ID:", citation.evidence_id)
            print("Chunk ID:", citation.chunk.chunk_id)
            print("Section:", citation.chunk.section_name)
            print("Retrieval rank:", citation.retrieval_rank)
            print("Text:", citation.chunk.text)
            print()

        print("========== Generation Statistics ==========")
        print("Actual prompt tokens:", generation.prompt_tokens)
        print("Completion tokens:", generation.completion_tokens)
        print("Total tokens:", generation.total_tokens)
        print(f"Latency: {generation.latency_seconds:.3f} seconds")

        if generation.prompt_tokens is not None:
            difference = prepared.estimated_prompt_tokens - generation.prompt_tokens
            print("Prompt estimate minus actual:", difference)

    finally:
        client.close()


if __name__ == "__main__":
    main()
