import asyncio
from importlib.metadata import version

from paper_rag.evaluation.evaluation_config import (
    EvaluationConfig,
)
from paper_rag.evaluation.ragas_evaluator import (
    RagasSample,
    create_ragas_evaluator,
)


async def main() -> None:
    config = EvaluationConfig()

    print("========== Evaluation Configuration ==========")
    print("RAGAS version:", version("ragas"))
    print("Evaluator:", config.llm_model)
    print("Base URL:", config.llm_base_url)
    print("Embedding model:", config.embedding_model)
    print("Embedding device:", config.embedding_device)
    print("Temperature:", config.llm_temperature)
    print(
        "Answer relevancy strictness:",
        config.answer_relevancy_strictness,
    )

    sample = RagasSample(
        user_input=("Which optimizer and learning rate were used to train the model?"),
        response=("The model was trained using Adam with a learning rate of 0.0001."),
        retrieved_contexts=(
            (
                "We trained the model using the Adam optimizer "
                "with a learning rate of 0.0001."
            ),
            "The model was evaluated on three benchmark datasets.",
        ),
        reference=("Adam optimizer with a learning rate of 0.0001."),
        answerable=True,
    )

    print("\n========== Evaluation Sample ==========")
    print("Question:", sample.user_input)
    print("Response:", sample.response)
    print("Reference:", sample.reference)

    print("\nRetrieved contexts:")

    for index, context in enumerate(
        sample.retrieved_contexts,
        start=1,
    ):
        print(f"Context {index}: {context}")

    async with create_ragas_evaluator(config) as evaluator:
        print("\n========== Running RAGAS Evaluation ==========")

        scores = await evaluator.evaluate(sample)

    print("\n========== Evaluation Results ==========")

    for name, score in scores.as_dict().items():
        print(f"\n{name}:")
        print("Status:", score.status)

        if score.value is None:
            print("Score: None")
        else:
            print(f"Score: {score.value:.4f}")

        print(f"Latency: {score.latency_seconds:.3f} seconds")

        if score.reason is not None:
            print("Reason:", score.reason)

    print("\n========== Summary ==========")

    results = scores.as_dict().values()

    print(
        "Successful metrics:",
        sum(score.status == "ok" for score in results),
    )
    print(
        "Skipped metrics:",
        sum(score.status == "skipped" for score in results),
    )
    print(
        "Failed metrics:",
        sum(score.status == "error" for score in results),
    )
    print(f"Total latency: {scores.total_seconds:.3f} seconds")


if __name__ == "__main__":
    asyncio.run(main())
