import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
from html import unescape
from itertools import groupby
from pathlib import Path

import pymupdf

from paper_rag.data.local_ocr import OCRError, OCRUnavailable, recognize_raster_page
from paper_rag.data.normalizer import clean_text
from paper_rag.data.pdf_tables import TableColumns, TableRow, extract_table_rows
from paper_rag.schemas import PageRegion, PaperDocument, PaperParagraph, PaperSection


class PaperPDFError(ValueError):
    """A PDF cannot be imported as a paper."""


@dataclass(frozen=True)
class PaperMetadata:
    title: str
    authors: str
    year: int | None
    page_count: int
    abstract: str


@dataclass(frozen=True)
class _TextBlock:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


@dataclass(frozen=True)
class _VisualLine:
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    text: str


_HYPHEN_PREFIXES = frozenset(
    {
        "anti",
        "co",
        "cross",
        "de",
        "end",
        "ex",
        "free",
        "full",
        "high",
        "low",
        "meta",
        "micro",
        "mini",
        "multi",
        "non",
        "one",
        "open",
        "post",
        "pre",
        "pro",
        "re",
        "real",
        "self",
        "semi",
        "sub",
        "super",
        "three",
        "trans",
        "two",
        "un",
        "under",
    }
)

_HEADER_NOISE_RE = re.compile(
    r"^(?:arXiv:|Proceedings\s+of\b|Published\s+as\b|Preprint\b|IEEE\b|ACM\b|©|"
    r"Copyright\b|Under\s+review\b|Submitted\s+to\b|Accepted\s+(?:at|for|to)\b|"
    r"Journal\s+of\b|Transactions\s+on\b|Vol\.?\s*\d+|Page\s+\d+|ISSN\b|DOI\b|10\.\d{4,9}/)",
    re.IGNORECASE,
)

_LOW_QUALITY_TITLE_RE = re.compile(
    r"(?:untitled|microsoft\s+word|\.pdf\b|\.tex\b|arxiv:|(?:^|\s)_{3,})",
    re.IGNORECASE,
)

_CAMELCASE_RE = re.compile(r"[a-z]{3,}[A-Z][a-z]{2,}")

_CAMELCASE_WHITELIST = frozenset(
    {
        "LaTeX",
        "BibTeX",
        "PyTorch",
        "TensorFlow",
        "OpenGL",
        "JavaScript",
        "TypeScript",
        "GitHub",
        "GitLab",
        "BitBucket",
        "macOS",
        "iPhone",
        "iPad",
        "YouTube",
        "WordPress",
        "DeepSeek",
        "ChatGPT",
        "OpenAI",
        "CoreML",
        "PyMuPDF",
        "FastAPI",
        "HuggingFace",
        "WebXR",
        "OpenXR",
        "GraphQL",
        "PostgreSQL",
        "MongoDB",
        "LangChain",
        "LlamaIndex",
        "ImageNet",
        "ResNet",
        "DenseNet",
        "MobileNet",
        "RoBERTa",
        "DeBERTa",
        "SciBERT",
        "BioBERT",
        "PageRank",
        "MapReduce",
        "PowerPoint",
        "DataFrame",
        "OpenCV",
        "DuckDB",
        "SciPy",
        "NumPy",
    }
)
_CAMELCASE_WHITELIST_LOWER = frozenset(item.lower() for item in _CAMELCASE_WHITELIST)

_BOGUS_AUTHOR_RE = re.compile(
    r"(?:microsoft|adobe|latex|unknown|admin|anonymous|untitled|\.pdf\b|\.tex\b|@)",
    re.IGNORECASE,
)

_AUTHOR_STOP_RE = re.compile(
    r"^(?:abstract\b|fig\.?(?:\s*\d+|\b)|figure\s*\d+|table\s*\d+|index\s+terms\b|"
    r"keywords\b|key\s+words\b|ccs\s+concepts\b|1\.?\s+introduction\b|i\.?\s+introduction\b|"
    r"\([a-z0-9]\)$)",
    re.IGNORECASE,
)

_AUTHOR_HONORIFIC_RE = re.compile(
    r"(?:,\s*)?\b(?:life\s+|senior\s+|student\s+|graduate\s+student\s+)?"
    r"(?:member|fellow)\s*,\s*(?:ieee|acm)\b",
    re.IGNORECASE,
)

_AFFILIATION_RE = re.compile(
    r"(?:@|https?://|\bdoi:|\be-?mail\b|\buniversity\b|\binstitute\b|\bdepartment\b|"
    r"\blaboratory\b|\blab\b|\bcollege\b|\bschool\b|\bcenter\b|\bcentre\b|\bacademy\b|"
    r"\bcorporation\b|\bcorresponding\s+author\b|\bequal\s+contribution\b)",
    re.IGNORECASE,
)

_ARXIV_YEAR_RE = re.compile(r"\barXiv:\s*(\d{2})(\d{2})\.\d{4,5}\b", re.IGNORECASE)
_FOUR_DIGIT_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_COPYRIGHT_YEAR_RE = re.compile(
    r"(?:©|\(c\)|copyright)\s*(19\d{2}|20\d{2})|"
    r"(19\d{2}|20\d{2})\s*(?:IEEE|ACM|Springer|Elsevier|ACL)\b",
    re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(
    r"\b(?:JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|MAY|JUN(?:E)?|"
    r"JUL(?:Y)?|AUG(?:UST)?|SEP(?:TEMBER)?|OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?)"
    r"[.,]?\s+(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_VENUE_HINT_RE = re.compile(
    r"\b(?:IEEE|ACM|Proceedings|Transactions|Conference|Symposium|Workshop|"
    r"Journal|Published|Preprint|CVPR|ICCV|ECCV|NeurIPS|ICML|ICLR|ACL|"
    r"EMNLP|SIGGRAPH|TVCG|CHI|UIST|AAAI|IJCAI|DOI)\b",
    re.IGNORECASE,
)

_ABSTRACT_START_RE = re.compile(
    r"^(?:(?:Abstract|abstract)(?:\s*[—–\-:.]\s*|\s*$|\s*\n)|ABSTRACT(?:\s*[—–\-:.]\s*|\s+))"
)
_ABSTRACT_STOP_RE = re.compile(
    r"^(?:(?:1(?:\.0)?|I)\s*\.?\s+introduction\b|introduction\b|keywords\b|"
    r"key\s+words\b|index\s+terms\b|ccs\s+concepts\b|categories\s+and\s+subject\b)",
    re.IGNORECASE,
)
_INLINE_ABSTRACT_STOP_RE = re.compile(
    r"\n\s*(?:index\s+terms|keywords|key\s+words|ccs\s+concepts|"
    r"(?:1(?:\.0)?|I)\s*\.?\s+introduction)\b",
    re.IGNORECASE,
)


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return clean_text(unescape(unicodedata.normalize("NFKC", value)))


def _join_lines_dehyphenated(lines: list[str]) -> str:
    acc = ""
    for raw_line in lines:
        part = raw_line.strip()
        if not part:
            continue
        if not acc:
            acc = part
            continue
        if acc.endswith("-") and not acc.endswith((" -", "--", "—", "–")):
            match = re.search(r"([A-Za-z]+)-$", acc)
            if match and part[:1].islower():
                if match.group(1).lower() in _HYPHEN_PREFIXES:
                    acc = f"{acc}{part}"
                else:
                    acc = f"{acc[:-1]}{part}"
                continue
            if match and part[:1].isupper():
                acc = f"{acc}{part}"
                continue
        acc = f"{acc} {part}"
    return _normalize_text(acc)


def _weighted_median_font_size(weighted_sizes: list[tuple[float, int]]) -> float:
    if not weighted_sizes:
        return 0.0
    ordered = sorted(weighted_sizes, key=lambda item: item[0])
    total_weight = sum(weight for _, weight in ordered)
    if total_weight <= 0:
        return 0.0
    midpoint = total_weight / 2.0
    cumulative = 0
    for size, weight in ordered:
        cumulative += weight
        if cumulative >= midpoint:
            return size
    return ordered[-1][0]


def _extract_visual_title(first_page: pymupdf.Page) -> tuple[str, float] | None:
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    page_dict = first_page.get_text("dict", flags=flags)
    weighted_sizes: list[tuple[float, int]] = []
    horizontal_lines: list[_VisualLine] = []

    for block in page_dict["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            if abs(line["dir"][0]) <= 0.9:
                continue
            raw_parts: list[str] = []
            line_weight = 0
            line_size_sum = 0.0
            for span in line["spans"]:
                span_text = span["text"]
                stripped_len = len(span_text.strip())
                if stripped_len > 0:
                    weighted_sizes.append((float(span["size"]), stripped_len))
                    line_weight += stripped_len
                    line_size_sum += float(span["size"]) * stripped_len
                raw_parts.append(span_text)
            if line_weight == 0:
                continue
            text = _normalize_text("".join(raw_parts))
            text = re.sub(r"[*†‡§¶]+\s*$", "", text).strip()
            if not text:
                continue
            line_size = line_size_sum / line_weight
            x0, y0, x1, y1 = line["bbox"]
            horizontal_lines.append(
                _VisualLine(x0=x0, y0=y0, x1=x1, y1=y1, size=line_size, text=text)
            )

    body_size = _weighted_median_font_size(weighted_sizes)
    if body_size <= 0.0 or not horizontal_lines:
        return None

    page_height = first_page.rect.height
    min_title_size = max(body_size * 1.25, 13.0)
    candidates = [
        line
        for line in horizontal_lines
        if line.y0 < page_height * 0.48
        and line.size >= min_title_size
        and sum(char.isalnum() for char in line.text) >= 2
        and not line.text.isdigit()
        and not _HEADER_NOISE_RE.match(line.text)
    ]
    if not candidates:
        return None

    max_size = max(line.size for line in candidates)
    title_lines = sorted(
        (line for line in candidates if line.size >= max_size - 1.2),
        key=lambda line: (round(line.y0, 1), line.x0),
    )

    rows: list[list[_VisualLine]] = []
    max_gap = max(max_size * 1.6, 22.0)
    for line in title_lines:
        if not rows:
            rows.append([line])
            continue
        prev_row = rows[-1]
        prev_y0 = sum(item.y0 for item in prev_row) / len(prev_row)
        prev_y1 = max(item.y1 for item in prev_row)
        row_tol = max(4.0, (prev_y1 - prev_y0) * 0.45)
        if abs(line.y0 - prev_y0) <= row_tol:
            prev_row.append(line)
            continue
        if len(rows) >= 4:
            break
        if line.y0 - prev_y1 > max_gap:
            break
        rows.append([line])

    row_texts = [
        " ".join(item.text for item in sorted(row, key=lambda item: item.x0))
        for row in rows
    ]
    title = _join_lines_dehyphenated(row_texts)
    if not title:
        return None
    title_y1 = max(item.y1 for row in rows for item in row)
    return title, title_y1


def _is_low_quality_title(title: str) -> bool:
    if not title or len(title) < 4:
        return True
    if _LOW_QUALITY_TITLE_RE.search(title):
        return True
    return "_" in title and " " not in title


def _has_concatenated_words(title: str) -> bool:
    for token in re.findall(r"[A-Za-z0-9]+", title):
        if not _CAMELCASE_RE.search(token):
            continue
        if (
            token in _CAMELCASE_WHITELIST
            or token.lower() in _CAMELCASE_WHITELIST_LOWER
        ):
            continue
        return True
    return False


def _titles_match(raw_meta: str, visual_title: str) -> bool:
    norm_meta = re.sub(r"\W+", "", raw_meta).lower()
    norm_visual = re.sub(r"\W+", "", visual_title).lower()
    if not norm_meta or not norm_visual:
        return False
    if norm_meta == norm_visual:
        return True
    return SequenceMatcher(None, norm_meta, norm_visual).ratio() >= 0.85


def _extract_paper_title(
    metadata: dict[str, object],
    visual_title: str | None,
    *,
    title_fallback: str | None,
    stem: str,
) -> str:
    raw_meta = _normalize_text(str(metadata.get("title") or ""))
    meta_low_quality = _is_low_quality_title(raw_meta)

    if visual_title and (
        meta_low_quality
        or (_has_concatenated_words(raw_meta) and _titles_match(raw_meta, visual_title))
    ):
        return visual_title
    if raw_meta and not meta_low_quality:
        return raw_meta
    if visual_title:
        return visual_title
    return title_fallback or stem


def _format_author_names(raw_author_text: str) -> str:
    cleaned = _normalize_text(raw_author_text)
    if not cleaned:
        return ""
    cleaned = _AUTHOR_HONORIFIC_RE.sub("", cleaned)
    cleaned = re.sub(r"[*†‡§¶]+", "", cleaned)
    cleaned = re.sub(r"(?<=[A-Za-z.])\d+(?:\s*,\s*\d+)*(?=\s|,|$)", "", cleaned)
    parts = re.split(r"\s*,\s*and\s+|\s+and\s+|[,;·|]+", cleaned)
    names: list[str] = []
    for part in parts:
        name = clean_text(part).strip(" .,-")
        if not name or len(name) < 2:
            continue
        if name.lower().startswith("and "):
            name = name[4:].strip()
        if not name or any(char.isdigit() for char in name):
            continue
        if len(name.split()) > 6:
            continue
        if _AFFILIATION_RE.search(name):
            continue
        names.append(name)

    if not names:
        return ""
    if len(names) > 3:
        formatted = f"{', '.join(names[:3])} et al."
    else:
        formatted = ", ".join(names)

    if len(formatted) <= 180:
        return formatted
    truncated = formatted[:177].rstrip(" ,")
    return f"{truncated}..."


def _extract_authors(
    first_page: pymupdf.Page,
    metadata: dict[str, object],
    title_y1: float | None,
) -> str:
    raw_meta_author = _normalize_text(str(metadata.get("author") or ""))
    if raw_meta_author and not _BOGUS_AUTHOR_RE.search(raw_meta_author):
        formatted = _format_author_names(raw_meta_author)
        if formatted:
            return formatted

    if title_y1 is None:
        return ""

    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    page_dict = first_page.get_text("dict", flags=flags)
    max_y = first_page.rect.height * 0.45
    candidate_lines: list[_VisualLine] = []

    for block in page_dict["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            if abs(line["dir"][0]) <= 0.9:
                continue
            x0, y0, x1, y1 = line["bbox"]
            if y0 < title_y1 - 2.0 or y0 >= max_y:
                continue
            non_empty_spans = [s for s in line["spans"] if s["text"].strip()]
            if not non_empty_spans:
                continue
            dominant_size = max(
                non_empty_spans, key=lambda s: len(s["text"].strip())
            )["size"]
            kept_parts: list[str] = []
            for span in line["spans"]:
                span_text = span["text"]
                stripped = span_text.strip()
                is_superscript = (
                    span["size"] < dominant_size * 0.78 or bool(span["flags"] & 1)
                )
                if (
                    stripped
                    and is_superscript
                    and re.fullmatch(r"[0-9,*†‡§¶a-z-]+", stripped)
                    and len(stripped) <= 6
                ):
                    continue
                kept_parts.append(span_text)
            text = _normalize_text("".join(kept_parts))
            if text:
                candidate_lines.append(
                    _VisualLine(
                        x0=x0,
                        y0=y0,
                        x1=x1,
                        y1=y1,
                        size=float(dominant_size),
                        text=text,
                    )
                )

    if not candidate_lines:
        return ""

    candidate_lines.sort(key=lambda line: (round(line.y0, 1), line.x0))
    rows: list[list[_VisualLine]] = []
    for line in candidate_lines:
        if not rows:
            rows.append([line])
            continue
        prev_y0 = rows[-1][0].y0
        if abs(line.y0 - prev_y0) <= 5.0:
            rows[-1].append(line)
        else:
            rows.append([line])

    author_chunks: list[str] = []
    last_author_y1: float | None = None
    for row in rows:
        ordered_row = sorted(row, key=lambda line: line.x0)
        row_text = ""
        for item in ordered_row:
            if not row_text:
                row_text = item.text
            elif item.text.startswith((",", ";", ".")):
                row_text = f"{row_text}{item.text}"
            else:
                row_text = f"{row_text} {item.text}"
        row_text = clean_text(row_text)
        row_y0 = min(item.y0 for item in ordered_row)
        row_y1 = max(item.y1 for item in ordered_row)

        if _AUTHOR_STOP_RE.match(row_text):
            break
        if last_author_y1 is not None and row_y0 - last_author_y1 > 36.0:
            break
        if len(row_text) > 140:
            break
        cleaned_row = clean_text(_AUTHOR_HONORIFIC_RE.sub("", row_text))
        if not cleaned_row or _AFFILIATION_RE.search(cleaned_row):
            continue
        author_chunks.append(cleaned_row)
        last_author_y1 = row_y1

    return _format_author_names(", ".join(author_chunks))


def _valid_year(year: int) -> int | None:
    return year if 1980 <= year <= 2035 else None


def _extract_year(
    first_page: pymupdf.Page, metadata: dict[str, object]
) -> int | None:
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    page_dict = first_page.get_text("dict", flags=flags)
    all_lines: list[str] = []
    for block in page_dict["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            text = _normalize_text("".join(span["text"] for span in line["spans"]))
            if text:
                all_lines.append(text)

    # (a) arXiv stamp on first page (including vertical watermarks)
    for line in all_lines:
        if "arxiv:" not in line.lower():
            continue
        years = [int(y) for y in _FOUR_DIGIT_YEAR_RE.findall(line)]
        for candidate in reversed(years):
            if valid := _valid_year(candidate):
                return valid
        if match := _ARXIV_YEAR_RE.search(line):
            yy = int(match.group(1))
            century = 1900 if yy >= 80 else 2000
            if valid := _valid_year(century + yy):
                return valid

    # (b) Copyright, month-year, and venue/publication lines on first page
    filtered_lines = [
        line for line in all_lines if "downloaded on" not in line.lower()
    ]
    for pattern in (_COPYRIGHT_YEAR_RE, _MONTH_YEAR_RE):
        for line in filtered_lines:
            for match in pattern.finditer(line):
                year_str = next((group for group in match.groups() if group), None)
                if year_str and (valid := _valid_year(int(year_str))):
                    return valid

    for line in filtered_lines:
        if not _VENUE_HINT_RE.search(line):
            continue
        years = [int(y) for y in _FOUR_DIGIT_YEAR_RE.findall(line)]
        for candidate in reversed(years):
            if valid := _valid_year(candidate):
                return valid

    # (c) PDF metadata creationDate
    creation_date = str(metadata.get("creationDate") or "")
    if (match := re.search(r"D:(\d{4})", creation_date)) and (
        valid := _valid_year(int(match.group(1)))
    ):
        return valid

    return None


def _extract_abstract(document: pymupdf.Document) -> str:
    collected_parts: list[str] = []
    collecting = False

    for page_index in range(min(2, document.page_count)):
        page = document[page_index]
        midpoint = page.cropbox.width / 2
        raw_blocks: list[_TextBlock] = []
        for block in page.get_text("blocks"):
            if block[6] != 0:
                continue
            raw_text = unescape(unicodedata.normalize("NFKC", str(block[4])))
            if not raw_text.strip():
                continue
            raw_blocks.append(
                _TextBlock(block[0], block[1], block[2], block[3], raw_text.strip())
            )

        for block in _order_blocks(raw_blocks, midpoint):
            text = block.text
            if not collecting:
                match = _ABSTRACT_START_RE.match(text)
                if not match:
                    continue
                collecting = True
                remainder = text[match.end() :].strip()
                if not remainder:
                    continue
                text = remainder
            elif _ABSTRACT_STOP_RE.match(clean_text(text)):
                collecting = False
                break

            inline_stop = _INLINE_ABSTRACT_STOP_RE.search(text)
            if inline_stop:
                prefix = text[: inline_stop.start()].strip()
                if prefix:
                    collected_parts.append(_join_lines_dehyphenated(prefix.splitlines()))
                collecting = False
                break

            joined = _join_lines_dehyphenated(text.splitlines())
            if joined:
                collected_parts.append(joined)

        if not collecting and collected_parts:
            break

    abstract = clean_text(" ".join(collected_parts))
    if len(abstract) <= 1500:
        return abstract
    truncated = abstract[:1497]
    if " " in truncated:
        truncated = truncated.rsplit(" ", 1)[0]
    return f"{truncated.rstrip(' ,.;:')}..."


def _extract_metadata_from_document(
    document: pymupdf.Document,
    path: Path,
    *,
    title_fallback: str | None = None,
) -> PaperMetadata:
    metadata = document.metadata or {}
    first_page = document[0]
    visual = _extract_visual_title(first_page)
    visual_title, title_y1 = visual if visual is not None else (None, None)

    title = _extract_paper_title(
        metadata,
        visual_title,
        title_fallback=title_fallback,
        stem=path.stem,
    )
    authors = _extract_authors(first_page, metadata, title_y1)
    year = _extract_year(first_page, metadata)
    abstract = _extract_abstract(document)

    return PaperMetadata(
        title=title,
        authors=authors,
        year=year,
        page_count=document.page_count,
        abstract=abstract,
    )


def extract_pdf_metadata(
    pdf_path: str | Path,
    *,
    title_fallback: str | None = None,
) -> PaperMetadata:
    """Extract normalized title and academic metadata without running full indexing or OCR."""
    path = Path(pdf_path)
    pdf_bytes = path.read_bytes()

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except pymupdf.FileDataError as exc:
        raise PaperPDFError(f"Cannot open PDF: {path.name}") from exc

    with document:
        if not document.is_pdf:
            raise PaperPDFError(f"Not a PDF document: {path.name}")
        if document.needs_pass:
            raise PaperPDFError(f"PDF requires a password: {path.name}")
        if document.page_count == 0:
            raise PaperPDFError(f"PDF has no extractable text: {path.name}")
        return _extract_metadata_from_document(
            document, path, title_fallback=title_fallback
        )


def _order_blocks(blocks: list[_TextBlock], midpoint: float) -> list[_TextBlock]:
    """Read simple two-column bands from left to right."""
    ordered = sorted(blocks, key=lambda block: (block.y0, block.x0))
    result: list[_TextBlock] = []

    def spans_middle(block: _TextBlock) -> bool:
        return block.x0 < midpoint < block.x1

    for spanning, band in groupby(ordered, key=spans_middle):
        group = list(band)
        if spanning:
            result.extend(group)
            continue

        left = [block for block in group if block.x1 <= midpoint]
        right = [block for block in group if block.x1 > midpoint]
        if (
            left
            and right
            and (
                max(left[0].y0, right[0].y0)
                < min(max(block.y1 for block in left), max(block.y1 for block in right))
            )
        ):
            result.extend(left)
            result.extend(right)
        else:
            result.extend(group)

    return result


def _merge_lines(lines: list[_TextBlock]) -> _TextBlock:
    return _TextBlock(
        x0=min(line.x0 for line in lines),
        y0=min(line.y0 for line in lines),
        x1=max(line.x1 for line in lines),
        y1=max(line.y1 for line in lines),
        text=" ".join(line.text for line in lines),
    )


def _page_paragraphs(
    page: pymupdf.Page, table_rows: list[TableRow]
) -> list[PaperParagraph]:
    midpoint = page.cropbox.width / 2
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    blocks: list[_TextBlock] = []

    for block in page.get_text("dict", flags=flags)["blocks"]:
        if block["type"] != 0:
            continue

        lines = []
        for line in block["lines"]:
            text = clean_text("".join(span["text"] for span in line["spans"]))
            if text:
                lines.append(_TextBlock(*line["bbox"], text))

        if not lines:
            continue

        left = [line for line in lines if line.x1 <= midpoint]
        right = [line for line in lines if line.x0 >= midpoint and line.x1 > midpoint]
        if left and right and len(left) + len(right) == len(lines):
            # A PDF text block can group lines from both columns.
            blocks.extend((_merge_lines(left), _merge_lines(right)))
        else:
            blocks.append(_merge_lines(lines))

    ordered = [
        block
        for block in _order_blocks(blocks, midpoint)
        if any(char.isalnum() for char in block.text)
    ]
    paragraphs = [
        PaperParagraph(paragraph_index=index, text=block.text)
        for index, block in enumerate(ordered)
    ]
    visible = page.rect
    for row in table_rows:
        box = (pymupdf.Rect(row.box) * page.rotation_matrix) & visible
        region = None
        if not box.is_empty:
            region = PageRegion(
                left=(box.x0 - visible.x0) / visible.width,
                top=(box.y0 - visible.y0) / visible.height,
                right=(box.x1 - visible.x0) / visible.width,
                bottom=(box.y1 - visible.y0) / visible.height,
            )
        paragraphs.append(
            PaperParagraph(
                paragraph_index=len(paragraphs),
                text=row.text,
                kind="table",
                table_row_region=region,
            )
        )
    return paragraphs


def parse_paper_pdf(
    pdf_path: str | Path,
    *,
    title_fallback: str | None = None,
    max_pages: int | None = None,
) -> PaperDocument:
    """Extract PDF text while keeping each section index equal to its page index."""
    path = Path(pdf_path)
    pdf_bytes = path.read_bytes()

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except pymupdf.FileDataError as exc:
        raise PaperPDFError(f"Cannot open PDF: {path.name}") from exc

    with document:
        if not document.is_pdf:
            raise PaperPDFError(f"Not a PDF document: {path.name}")
        if document.needs_pass:
            raise PaperPDFError(f"PDF requires a password: {path.name}")
        if max_pages is not None and document.page_count > max_pages:
            raise PaperPDFError(f"PDF 最多支持 {max_pages} 页。")
        if document.page_count == 0:
            raise PaperPDFError(f"PDF has no extractable text: {path.name}")

        extracted_meta = _extract_metadata_from_document(
            document, path, title_fallback=title_fallback
        )
        sections: list[PaperSection] = []
        previous_tables: list[TableColumns] = []
        ocr_tables: list[TableColumns] = []
        missing_ocr = None
        saw_raster = False

        for page_index, page in enumerate(document):
            table_rows, previous_tables = extract_table_rows(page, previous_tables)
            paragraphs = _page_paragraphs(page, table_rows)
            ocr = False
            if not paragraphs and page.get_image_info():
                saw_raster = True
                try:
                    paragraphs = recognize_raster_page(page, ocr_tables)
                    ocr = True
                except OCRUnavailable as exc:
                    missing_ocr = exc
                except OCRError as exc:
                    raise PaperPDFError(f"第 {page_index + 1} 页：{exc}") from exc
            if not ocr:
                ocr_tables.clear()
            if paragraphs:
                sections.append(
                    PaperSection(
                        section_index=page_index,
                        section_name=f"Page {page_index + 1}",
                        paragraphs=paragraphs,
                        ocr=ocr,
                    )
                )

    if not sections:
        if missing_ocr is not None:
            raise PaperPDFError(str(missing_ocr)) from missing_ocr
        if saw_raster:
            raise PaperPDFError("扫描页没有可用文字。请检查图片清晰度和 OCR 语言设置。")
        raise PaperPDFError(f"PDF has no extractable text: {path.name}")

    return PaperDocument(
        paper_id=f"pdf-{sha256(pdf_bytes).hexdigest()}",
        title=extracted_meta.title,
        abstract=extracted_meta.abstract,
        authors=extracted_meta.authors,
        year=extracted_meta.year,
        page_count=extracted_meta.page_count,
        split="library",
        sections=sections,
    )
