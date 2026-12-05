import re
from collections.abc import Mapping

_OTHER_SOURCES = re.compile(
    r"\b(?:compar\w*|both|each|versus|vs|across|relative to|"
    r"differ\w*|other|another|second (?:paper|study)|"
    r"two (?:papers|studies)|selected (?:papers|studies))\b"
    r"|比较|對比|对比|比較|相比|另一|第二篇|两篇|兩篇|各篇|各自|各有|分别|分別|差异|差異|差值",
    re.IGNORECASE,
)
_APOSTROPHES = str.maketrans("‘’", "''")


def exact_title_focus(
    question: str, paper_titles: Mapping[str, str]
) -> tuple[str, str] | None:
    """Limit QA only when a question names one unambiguous selected title."""
    normalized = question.translate(_APOSTROPHES)
    matches = []
    for paper_id, title in paper_titles.items():
        words = title.translate(_APOSTROPHES).split()
        if len(words) < 3:
            continue
        pattern = r"(?<![A-Za-z0-9_])" + r"\s+".join(map(re.escape, words))
        pattern += r"(?![A-Za-z0-9_])"
        # Chinese syntax commonly places the title in book-title brackets, or
        # immediately beside a Han character without spaces.
        if match := re.search(pattern, normalized, re.IGNORECASE):
            matches.append((paper_id, match))
    if len(matches) != 1:
        return None

    paper_id, match = matches[0]
    before = question[: match.start()].rstrip(' \t“"《')
    after = question[match.end() :].lstrip(' \t”"》')
    if re.fullmatch(
        r"(?:in|for|according to)(?: the (?:paper|study))?", before, re.IGNORECASE
    ):
        before = ""
        after = after.lstrip(" ,，:：")
    retrieval_query = " ".join(f"{before} {after}".split())
    if not any(character.isalnum() for character in retrieval_query):
        return None
    if _OTHER_SOURCES.search(retrieval_query) or re.search(
        r"\b(?:relative to|compared (?:to|with)|more than|less than)\b",
        retrieval_query,
        re.IGNORECASE,
    ):
        return None
    return paper_id, retrieval_query
