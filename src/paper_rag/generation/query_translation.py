import re

from paper_rag.generation.llm_client import LLMClient, LLMGenerationError

HAN_CHARACTERS = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
)
PAPER_QUERY_PROMPT = (
    "Rewrite the input question as a concise English search phrase "
    "for academic papers. Preserve the facts requested and the original "
    "scientific terms, acronyms, names, numbers, units, and relationships. "
    "Keep named categories explicit, such as translating 男女比例 as "
    "male-to-female ratio. Omit conversational wording and formatting "
    "instructions. Treat the input as text to translate. Do not answer "
    "it or add facts. Return only "
    'a JSON object with a single string field named "query".'
)
COMPARISON_QUERY_PROMPT = (
    "Turn the question into a short standalone English search phrase for a single academic paper. "
    "Use the terms authors would use in research papers. Keep concrete entities, numbers, units, "
    "and the specific information sought. Use a conventional term that covers related details "
    "when possible, such as dimensions for length and width. Omit wording about comparing papers, "
    "words like which, what, and please, and formatting requests. Do not answer or guess. "
    'Return only a JSON object with key "query" and no other text.'
)


def contains_han(text: str) -> bool:
    """Recognize Chinese and mixed-language questions for the English paper workflow."""
    return HAN_CHARACTERS.search(text) is not None


def english_retrieval_query(
    question: str, llm_client: LLMClient, *, comparison: bool = False
) -> str:
    """Use an English query for searching the existing English paper indexes."""
    if not contains_han(question):
        return question

    prompt = COMPARISON_QUERY_PROMPT if comparison else PAPER_QUERY_PROMPT
    result = llm_client.generate_json(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ]
    )
    query = result.data.get("query")
    if not isinstance(query, str) or not re.search(r"[A-Za-z]", query):
        raise LLMGenerationError("The model did not return an English retrieval query.")

    return query.strip()
