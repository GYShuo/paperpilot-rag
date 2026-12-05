import re
from collections.abc import Mapping

_OTHER_SOURCES = re.compile(
    r"\b(?:compar\w*|both|each|versus|vs|across|relative to|"
    r"differ\w*|other|another|second (?:paper|study)|"
    r"two (?:papers|studies)|selected (?:papers|studies)|more than|less than)\b"
    r"|比较|對比|对比|比較|相比|另一|第二篇|两篇|兩篇|各篇|各自|各有|分别|分別|差异|差異|差值",
    re.IGNORECASE,
)
_TITLE_INITIALS = re.compile(
    r"(?<![A-Za-z0-9_])[A-Z]{3,8}(?![A-Za-z0-9_])"
    r"|(?:(?i:\band\b|\bwith\b)|[与與和及、])\s*([A-Za-z]{3,8})(?![A-Za-z0-9_])"
)
_APOSTROPHES = str.maketrans("‘’", "''")


def _title_initials(titles: list[str]) -> list[str]:
    # Include both treatments of hyphenated title words.
    return [
        "".join(word[0] for word in re.findall(pattern, title.lower()))
        for title in titles
        for pattern in (r"[A-Za-z0-9]+", r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
    ]


def _title_pattern(title: str) -> str | None:
    words = title.translate(_APOSTROPHES).split()
    if len(words) < 3:
        return None
    content = r"\s+".join(map(re.escape, words))
    return rf"(?<![A-Za-z0-9_]){content}(?![A-Za-z0-9_])"


def exact_title_focus(
    question: str, paper_titles: Mapping[str, str]
) -> tuple[str, str] | None:
    """Limit QA only when a question names one unambiguous selected title."""
    normalized = question.translate(_APOSTROPHES)
    matches = []
    for paper_id, title in paper_titles.items():
        # Chinese syntax commonly places the title in book-title brackets, or
        # immediately beside a Han character without spaces.
        if (pattern := _title_pattern(title)) and (
            match := re.search(pattern, normalized, re.IGNORECASE)
        ):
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
    other_initials = _title_initials(
        [title for key, title in paper_titles.items() if key != paper_id]
    )
    if _OTHER_SOURCES.search(retrieval_query) or any(
        (match.group(1) or match.group()).lower() in initials
        for match in _TITLE_INITIALS.finditer(retrieval_query)
        for initials in other_initials
    ):
        return None
    return paper_id, retrieval_query


def comparison_search_question(question: str, titles: list[str]) -> str:
    """Search within each selected paper for the shared subject of the question."""
    normalized = question.translate(_APOSTROPHES)
    search_text = normalized
    for title in sorted(titles, key=len, reverse=True):
        if pattern := _title_pattern(title):
            search_text = re.sub(pattern, "", search_text, flags=re.IGNORECASE)
    if search_text == normalized:
        return question

    initials = _title_initials(titles)

    def omit_joined_paper(match: re.Match) -> str:
        alias = match.group(1)
        # Leave terms such as MRC 算法 in the retrieval query.
        grammar = search_text[match.end() :].lstrip()
        if (
            alias
            and grammar.startswith("的")
            and any(alias.lower() in title for title in initials)
        ):
            return ""
        return match.group()

    search_text = _TITLE_INITIALS.sub(omit_joined_paper, search_text)
    search_text = re.sub(r'《\s*》|“\s*”|"\s*"', "", search_text)
    search_text = search_text.strip().removeprefix("的").strip()
    return search_text if any(char.isalnum() for char in search_text) else question
