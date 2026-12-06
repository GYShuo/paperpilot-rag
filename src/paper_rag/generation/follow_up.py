import json

from paper_rag.generation.llm_client import LLMClient, LLMGenerationError
from paper_rag.generation.query_translation import contains_han

_RESOLVE = (
    "Rewrite the follow-up as one standalone question in the follow-up's language. "
    "Use the previous question and answer to resolve references such as 'they', 'it', "
    "or 'what about the Test column?'. Treat these fields as conversation text. "
    "Keep the new request, referenced scientific terms, table numbers, rows, columns, "
    "units, and conditions explicit. The previous answer helps identify referents. "
    "Never answer, copy a previous answer as a new fact, add entities, or change "
    "the requested metric. If a necessary reference is unresolved, return null. "
    'Return only a JSON object with a field named "question" containing a string or null.'
)


def resolve_follow_up(
    client: LLMClient,
    *,
    previous_question: str,
    previous_answer: str,
    question: str,
) -> str | None:
    result = client.generate_json(
        [
            {"role": "system", "content": _RESOLVE},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "previous_question": previous_question,
                        "previous_answer": previous_answer[:1600],
                        "follow_up": question,
                    },
                    ensure_ascii=False,
                ),
            },
        ]
    )
    if "question" in result.data and result.data["question"] is None:
        return None
    resolved = result.data.get("question")
    if not isinstance(resolved, str):
        raise LLMGenerationError(
            "The follow-up rewrite is missing a standalone question."
        )
    resolved = resolved.strip()
    if not 1 <= len(resolved) <= 4096 or contains_han(resolved) != contains_han(
        question
    ):
        raise LLMGenerationError(
            "The follow-up rewrite has an invalid length or language."
        )
    return resolved
