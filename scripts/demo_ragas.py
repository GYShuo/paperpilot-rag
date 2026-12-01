import asyncio
import math
import os
from importlib.metadata import version
from time import perf_counter

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness


async def main() -> None:
    load_dotenv()

    api_key = os.environ["EVAL_LLM_API_KEY"]
    base_url = os.environ["EVAL_LLM_BASE_URL"].rstrip("/")
    model = os.environ["EVAL_LLM_MODEL"]

    temperature = float(os.environ.get("EVAL_LLM_TEMPERATURE", "0.0"))
    timeout = float(os.environ.get("EVAL_LLM_TIMEOUT", "60"))
    max_retries = int(os.environ.get("EVAL_LLM_MAX_RETRIES", "1"))

    # Prevent accidental use of a different or paid model.
    allowed_endpoints = {
        (
            "glm-4.7-flash",
            "https://open.bigmodel.cn/api/paas/v4",
        ),
        (
            "openai/gpt-oss-20b",
            "https://api.groq.com/openai/v1",
        ),
    }

    if (model, base_url) not in allowed_endpoints:
        raise ValueError("Unexpected evaluation model or endpoint.")

    print("========== RAGAS Configuration ==========")
    print("RAGAS version:", version("ragas"))
    print("Model:", model)
    print("Base URL:", base_url)
    print("Temperature:", temperature)

    async with AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
    ) as client:
        llm = llm_factory(
            model=model,
            provider="openai",
            client=client,
            temperature=temperature,
            max_tokens=4096,
        )

        metric = Faithfulness(llm=llm)

        question = "Which optimizer and learning rate were used to train the model?"

        contexts = [
            "We trained the model using the Adam optimizer ",
            "with a learning rate of 0.0001.",
            "The model was evaluated on three benchmark datasets.",
        ]

        cases = [
            (
                "Grounded answer",
                "The model uses Adam with a learning rate of 0.0001.",
            ),
            (
                "Partially unsupported answer",
                "The model uses Adam with a learning rate of 0.01.",
            ),
        ]

        for name, response in cases:
            print(f"\n========== {name} ==========")
            print("Question:", question)
            print("Response:", response)

            start = perf_counter()

            result = await metric.ascore(
                user_input=question,
                response=response,
                retrieved_contexts=contexts,
            )

            elapsed = perf_counter() - start
            score = float(result.value)

            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise RuntimeError(f"Invalid Faithfulness score: {score}")

            print(f"Faithfulness: {score:.4f}")
            print(f"Latency: {elapsed:.3f} seconds")


if __name__ == "__main__":
    asyncio.run(main())
