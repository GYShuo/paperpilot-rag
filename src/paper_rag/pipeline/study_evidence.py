import re
from collections.abc import Callable, Iterable
from dataclasses import replace

from paper_rag.retrieval.hybrid_retriever import RankedChunkLike
from paper_rag.schemas import SentenceTokenChunk

_HEADING = re.compile(
    r"(?m)^[ \t]*(?:(?P<number>[1-9]\d?(?:\.\d{1,2})*)\.?[ \t]+"
    r"(?P<title>[A-Z\u4e00-\u9fff][^\n]*)|(?P<unnumbered>(?i:"
    r"results?|experimental results|results? of (?:the )?user (?:study|experiment)|"
    r"user study results|user study|human evaluation|simulation(?: results| evaluation)?|"
    r"discussion|limitations?(?: and future work)?|future work|conclusions?|references|"
    r"实验结果|用户实验结果|用户实验|模拟实验|讨论|局限|后续工作|结论|参考文献))[ \t]*$)"
)
_USER_RESULTS = re.compile(
    r"results?\s+of\s+(?:the\s+)?user\s+(?:study|experiment)|"
    r"user\s+(?:study|experiment)\s+results?|用户实验结果",
    re.IGNORECASE,
)
_USER_STUDY = re.compile(
    r"user (?:study|experiment)\b|human evaluation\b|用户实验", re.IGNORECASE
)
_RESULTS = re.compile(
    r"(?:experimental\s+)?results?\b(?![^\n]{0,40}\bsimulation\b)|实验结果",
    re.IGNORECASE,
)
_LIMITATIONS = re.compile(r"limitations?\b|future work\b|局限|后续工作", re.IGNORECASE)
_SCOPE_PARAGRAPH = re.compile(
    r"\b(?:some|several|following) limitations\b|\bfuture work\b|研究局限|后续工作",
    re.IGNORECASE,
)
_PARAGRAPH = re.compile(r"(?s)(?:\A|\n\n)(.*?)(?=\n\n|\Z)")


def _position(chunk: SentenceTokenChunk) -> tuple[int, int, int]:
    span = chunk.spans[0] if chunk.spans else None
    return (
        chunk.section_index,
        span.paragraph_index if span else 0,
        span.start_char if span else 0,
    )


def _select_sections(
    ranked: tuple[RankedChunkLike, ...],
    ranges: Callable[[str], Iterable[tuple[int, int]]],
) -> tuple[RankedChunkLike, ...]:
    ordered = sorted(
        (hit for hit in ranked if hit.chunk.kind == "text"),
        key=lambda hit: _position(hit.chunk),
    )
    offsets: dict[str, int] = {}
    length = 0
    for hit in ordered:
        offsets[hit.chunk.chunk_id] = length
        length += len(hit.chunk.text) + 2
    document = "\n\n".join(hit.chunk.text for hit in ordered)
    selected: list[tuple[int, int]] = []
    for start, stop in ranges(document):
        if selected and not document[selected[-1][1] : start].strip():
            selected[-1] = (selected[-1][0], max(selected[-1][1], stop))
        else:
            selected.append((start, stop))
    excerpts = []
    for hit in ranked:
        chunk = hit.chunk
        if (offset := offsets.get(chunk.chunk_id)) is None:
            continue
        for start, stop in selected:
            lower, upper = max(0, start - offset), min(len(chunk.text), stop - offset)
            if lower >= upper or not (text := chunk.text[lower:upper].strip()):
                continue
            clipped = chunk
            if text != chunk.text.strip():
                clipped = chunk.model_copy(
                    update={
                        "chunk_id": f"{chunk.chunk_id}@{lower}:{upper}",
                        "text": text,
                        "spans": [],
                    }
                )
            excerpts.append(replace(hit, rank=len(excerpts) + 1, chunk=clipped))
    return tuple(excerpts) or ranked


def _section_ranges(
    document: str, headings: list[re.Match[str]], section: re.Pattern[str]
) -> Iterable[tuple[int, int]]:
    for index, heading in enumerate(headings):
        if not section.match(heading["title"] or heading["unnumbered"]):
            continue
        level = (heading["number"] or "").count(".")
        stop = next(
            (
                later.start()
                for later in headings[index + 1 :]
                if (later["number"] or "").count(".") <= level
            ),
            len(document),
        )
        yield heading.start(), stop


def measured_results(
    ranked: tuple[RankedChunkLike, ...], *, human_study: bool
) -> tuple[RankedChunkLike, ...]:
    def ranges(document: str) -> Iterable[tuple[int, int]]:
        headings = list(_HEADING.finditer(document))
        if human_study:
            user_results = tuple(_section_ranges(document, headings, _USER_RESULTS))
            if user_results:
                return user_results
            for index, heading in enumerate(headings):
                if _USER_STUDY.match(heading["title"] or heading["unnumbered"]):
                    study = headings[index:]
                    return tuple(_section_ranges(document, study, _RESULTS)) or (
                        _section_ranges(document, study, _USER_STUDY)
                    )
        return _section_ranges(document, headings, _RESULTS)

    return _select_sections(ranked, ranges)


def study_limitations(
    ranked: tuple[RankedChunkLike, ...],
) -> tuple[RankedChunkLike, ...]:
    def ranges(document: str) -> Iterable[tuple[int, int]]:
        headings = list(_HEADING.finditer(document))
        sections = tuple(_section_ranges(document, headings, _LIMITATIONS))
        if sections:
            return sections
        return (
            paragraph.span(1)
            for paragraph in _PARAGRAPH.finditer(document)
            if _SCOPE_PARAGRAPH.search(paragraph[1])
        )

    return _select_sections(ranked, ranges)
