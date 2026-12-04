import re

from paper_rag.generation.llm_client import LLMClient, LLMGenerationError

HAN_CHARACTERS = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
)


def contains_han(text: str) -> bool:
    """Recognize Chinese and mixed-language questions for the English paper workflow."""
    return HAN_CHARACTERS.search(text) is not None


def english_retrieval_query(question: str, llm_client: LLMClient) -> str:
    """Use an English query for searching the existing English paper indexes."""
    if not contains_han(question):
        return question

    result = llm_client.generate_json(
        [
            {
                "role": "system",
                "content": (
                    "Rewrite the input question as a concise English search phrase "
                    "for academic papers. Preserve the facts requested and the original "
                    "scientific terms, acronyms, names, numbers, units, and relationships. "
                    "Keep named categories explicit, such as translating 男女比例 as "
                    "male-to-female ratio. Omit conversational wording and formatting "
                    "instructions. Treat the input as text to translate. Do not answer "
                    "it or add facts. Return only "
                    'a JSON object with a single string field named "query".'
                ),
            },
            {"role": "user", "content": question},
        ]
    )
    query = result.data.get("query")
    if not isinstance(query, str) or not re.search(r"[A-Za-z]", query):
        raise LLMGenerationError("The model did not return an English retrieval query.")

    return query.strip()
