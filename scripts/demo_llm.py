import json

from paper_rag.generation.config import LLMConfig
from paper_rag.generation.llm_client import LLMClient


def main() -> None:
    config = LLMConfig()
    client = LLMClient(config)

    print("========== LLM API Demo ==========")
    print("Model:", config.model)
    print("Base URL:", config.base_url)
    print("Temperature:", config.temperature)
    print("Reasoning effort:", config.reasoning_effort)

    try:
        result = client.generate_json(
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Explain what retrieval-augmented generation "
                        "is in one sentence. Return a JSON object "
                        "with a single field named 'answer'."
                    ),
                },
            ],
        )

        print("\n========== Generation Result ==========")

        print(
            json.dumps(
                result.data,
                ensure_ascii=False,
                indent=2,
            )
        )

        print("\n========== Generation Statistics ==========")
        print("Model:", result.model)
        print("Prompt tokens:", result.prompt_tokens)
        print("Completion tokens:", result.completion_tokens)
        print("Total tokens:", result.total_tokens)
        print(f"Latency: {result.latency_seconds:.3f} seconds")
        print("Finish reason:", result.finish_reason)

    finally:
        client.close()


if __name__ == "__main__":
    main()
