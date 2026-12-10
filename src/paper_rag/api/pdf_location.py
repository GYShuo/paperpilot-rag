import math
import re
import unicodedata
from base64 import b64encode
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from functools import cache
from html import escape
from pathlib import Path
from string import Template
from threading import Lock
from typing import Literal

import pymupdf

from paper_rag.schemas import PageRegion

MAX_PAGE_CACHE_ENTRIES = 24
MAX_PAGE_IMAGE_EDGE = 2200
_MIN_WORDS_MATCH_TOKENS = 3
_MIN_WORDS_COVERAGE = 0.72
_MIN_CLAUSE_LENGTH = 18

_LINE_WRAP_HYPHEN_RE = re.compile(r"([A-Za-z])[-‐\xad](?:\r?\n\s*|\s+)([a-z])")
_EDGE_JUNK_RE = re.compile(
    r'^(?:["\'“”‘’…]+|\.{2,}|\s)+|(?:["\'“”‘’…]+|\.{2,}|\s)+$'
)
_CLAUSE_SPLIT_RE = re.compile(r"[.;!?]+|\.{2,}|…|\n+")

_PAGE_CACHE: OrderedDict[tuple[str, int, float], tuple[bytes, int, int, int]] = (
    OrderedDict()
)
_PAGE_CACHE_LOCK = Lock()


@dataclass(frozen=True)
class PageLocationResult:
    page: int
    page_count: int
    width: float
    height: float
    strategy: Literal["box", "exact", "words", "clause", "none"]
    matches: list[PageRegion]


@dataclass(frozen=True)
class _RawPageWord:
    rect: pymupdf.Rect
    raw: str
    norm: str
    block_no: int
    line_no: int


@dataclass(frozen=True)
class _PageWordToken:
    norm: str
    rects: tuple[pymupdf.Rect, ...]


@dataclass
class _LineCluster:
    avg_y0: float
    avg_y1: float
    rects: list[pymupdf.Rect]

    def accepts(self, rect: pymupdf.Rect) -> bool:
        line_h = self.avg_y1 - self.avg_y0
        min_h = min(line_h, rect.height)
        if min_h <= 0:
            return False
        overlap_y = min(self.avg_y1, rect.y1) - max(self.avg_y0, rect.y0)
        return overlap_y > 0.25 * min_h

    def add(self, rect: pymupdf.Rect) -> None:
        count = len(self.rects)
        self.avg_y0 = (self.avg_y0 * count + rect.y0) / (count + 1)
        self.avg_y1 = (self.avg_y1 * count + rect.y1) / (count + 1)
        self.rects.append(rect)


@cache
def _template() -> Template:
    path = Path(__file__).resolve().parents[1] / "web" / "pdf-location.html"
    return Template(path.read_text(encoding="utf-8"))


def parse_page_region(value: str, quad: str | None = None) -> PageRegion:
    keys = ("left", "top", "right", "bottom")
    coordinates = value.split(",")
    if len(coordinates) != len(keys):
        raise ValueError("Expected four page coordinates.")
    corners = None
    if quad is not None:
        flattened = quad.split(",")
        if len(flattened) != 8:
            raise ValueError("Expected four coordinate pairs.")
        corners = list(zip(flattened[::2], flattened[1::2], strict=True))
    return PageRegion.model_validate(
        {**dict(zip(keys, coordinates, strict=True)), "quad": corners}
    )


def _clip_path(region: PageRegion) -> str:
    if region.quad is None:
        return "none"
    width = region.right - region.left
    height = region.bottom - region.top
    corners = (
        f"{100 * (x - region.left) / width:.4f}% {100 * (y - region.top) / height:.4f}%"
        for x, y in region.quad
    )
    return f"polygon({', '.join(corners)})"


def render_pdf_location(
    data: bytes, page_number: int, region: PageRegion, title: str, pdf_url: str
) -> str:
    with pymupdf.open(stream=data, filetype="pdf") as document:
        if not 1 <= page_number <= document.page_count:
            raise IndexError("PDF page does not exist.")
        page = document[page_number - 1]
        bounds = page.rect
        row = pymupdf.Rect(
            bounds.x0 + bounds.width * region.left,
            bounds.y0 + bounds.height * region.top,
            bounds.x0 + bounds.width * region.right,
            bounds.y0 + bounds.height * region.bottom,
        )
        margin = min(90, max(42, row.height))
        crop = (row + (-18, -margin, 18, margin)) & bounds
        scale = min(2.5, 1600 / max(crop.width, crop.height))
        matrix = pymupdf.Matrix(scale, scale)
        image = page.get_pixmap(matrix=matrix, clip=crop, annots=False)

    mark = row * matrix
    return _template().substitute(
        title=escape(title),
        page=page_number,
        pdf_url=escape(pdf_url, quote=True),
        png=b64encode(image.tobytes("png")).decode("ascii"),
        width=image.width,
        height=image.height,
        display_width=min(880, max(520, round(crop.width * 1.6))),
        left=f"{100 * (mark.x0 - image.x) / image.width:.4f}%",
        top=f"{100 * (mark.y0 - image.y) / image.height:.4f}%",
        mark_width=f"{100 * mark.width / image.width:.4f}%",
        mark_height=f"{100 * mark.height / image.height:.4f}%",
        clip_path=_clip_path(region),
    )


def normalize_page_scale(scale: float) -> float:
    try:
        numeric = float(scale)
    except (TypeError, ValueError):
        return 2.0
    if not math.isfinite(numeric):
        return 2.0
    if numeric <= 1.75:
        return 1.5
    if numeric <= 2.25:
        return 2.0
    return 2.5


def _open_pdf_document(data: bytes) -> pymupdf.Document:
    if not data:
        raise RuntimeError("Empty or unreadable PDF data.")
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise RuntimeError("Failed to open PDF document.") from exc
    if not document.is_pdf:
        document.close()
        raise RuntimeError("Input is not a valid PDF document.")
    if document.needs_pass:
        document.close()
        raise RuntimeError("Encrypted PDF documents are not supported.")
    return document


def render_pdf_page_png(
    data: bytes,
    sha256_hex: str,
    page_number: int,
    scale: float = 2.0,
) -> tuple[bytes, int, int, int]:
    norm_scale = normalize_page_scale(scale)
    cache_key = (sha256_hex, page_number, norm_scale)
    with _PAGE_CACHE_LOCK:
        cached = _PAGE_CACHE.get(cache_key)
        if cached is not None:
            _PAGE_CACHE.move_to_end(cache_key)
            return cached

    with _open_pdf_document(data) as document:
        page_count = int(document.page_count)
        if not 1 <= page_number <= page_count:
            raise IndexError("PDF page does not exist.")
        page = document[page_number - 1]
        bounds = page.rect
        max_dim = max(bounds.width, bounds.height)
        if max_dim <= 0:
            raise ValueError("PDF page has invalid dimensions.")
        effective_scale = norm_scale
        if max_dim * norm_scale > MAX_PAGE_IMAGE_EDGE:
            effective_scale = MAX_PAGE_IMAGE_EDGE / max_dim
        matrix = pymupdf.Matrix(effective_scale, effective_scale)
        pixmap = page.get_pixmap(matrix=matrix, annots=False)
        result = (
            pixmap.tobytes("png"),
            int(pixmap.width),
            int(pixmap.height),
            page_count,
        )

    with _PAGE_CACHE_LOCK:
        existing = _PAGE_CACHE.get(cache_key)
        if existing is not None:
            _PAGE_CACHE.move_to_end(cache_key)
            return existing
        _PAGE_CACHE[cache_key] = result
        _PAGE_CACHE.move_to_end(cache_key)
        while len(_PAGE_CACHE) > MAX_PAGE_CACHE_ENTRIES:
            _PAGE_CACHE.popitem(last=False)
    return result


def _rect_to_region(rect: pymupdf.Rect, bounds: pymupdf.Rect) -> PageRegion | None:
    if bounds.width <= 0 or bounds.height <= 0:
        return None
    clipped = pymupdf.Rect(rect) & bounds
    if clipped.is_empty:
        return None
    left = min(1.0, max(0.0, (clipped.x0 - bounds.x0) / bounds.width))
    top = min(1.0, max(0.0, (clipped.y0 - bounds.y0) / bounds.height))
    right = min(1.0, max(0.0, (clipped.x1 - bounds.x0) / bounds.width))
    bottom = min(1.0, max(0.0, (clipped.y1 - bounds.y0) / bounds.height))
    if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
        return None
    return PageRegion(left=left, top=top, right=right, bottom=bottom)


def _merge_line_rects(rects: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    valid = [
        pymupdf.Rect(rect)
        for rect in rects
        if not rect.is_empty and rect.width > 0 and rect.height > 0
    ]
    if not valid:
        return []

    clusters: list[_LineCluster] = []
    for rect in valid:
        placed = False
        for cluster in clusters:
            if cluster.accepts(rect):
                cluster.add(rect)
                placed = True
                break
        if not placed:
            clusters.append(
                _LineCluster(avg_y0=rect.y0, avg_y1=rect.y1, rects=[rect])
            )

    clusters.sort(key=lambda cluster: cluster.avg_y0)
    merged: list[pymupdf.Rect] = []
    for cluster in clusters:
        ordered = sorted(cluster.rects, key=lambda rect: (rect.x0, rect.x1))
        current = pymupdf.Rect(ordered[0])
        for rect in ordered[1:]:
            line_height = max(current.height, rect.height)
            if rect.x0 - current.x1 < 1.2 * line_height:
                current = current | rect
            else:
                merged.append(current)
                current = pymupdf.Rect(rect)
        merged.append(current)
    return merged


def _clean_quote_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _LINE_WRAP_HYPHEN_RE.sub(r"\1\2", normalized)
    collapsed = re.sub(r"\s+", " ", normalized).strip()
    while collapsed:
        stripped = _EDGE_JUNK_RE.sub("", collapsed).strip()
        if stripped == collapsed:
            break
        collapsed = stripped
    return collapsed


def _normalize_word_token(word: str) -> str:
    normalized = unicodedata.normalize("NFKC", word).casefold()
    return "".join(ch for ch in normalized if ch.isalnum())


def _tokenize_quote(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _LINE_WRAP_HYPHEN_RE.sub(r"\1\2", normalized)
    tokens: list[str] = []
    for part in normalized.split():
        token = _normalize_word_token(part)
        if token:
            tokens.append(token)
    return tokens


def _build_page_word_index(
    page: pymupdf.Page,
) -> tuple[list[_PageWordToken], dict[str, list[int]]]:
    raw_words = page.get_text("words")
    filtered: list[_RawPageWord] = []
    for x0, y0, x1, y1, word, block_no, line_no, _word_no in raw_words:
        norm = _normalize_word_token(word)
        if not norm:
            continue
        rect = pymupdf.Rect(x0, y0, x1, y1)
        if rect.is_empty or rect.width <= 0 or rect.height <= 0:
            continue
        filtered.append(
            _RawPageWord(
                rect=rect,
                raw=word,
                norm=norm,
                block_no=int(block_no),
                line_no=int(line_no),
            )
        )

    page_tokens: list[_PageWordToken] = []
    idx = 0
    total = len(filtered)
    while idx < total:
        cur = filtered[idx]
        if idx + 1 < total and cur.raw.rstrip().endswith(("-", "\xad", "\u2010")):
            nxt = filtered[idx + 1]
            is_line_end = (
                nxt.block_no != cur.block_no
                or nxt.line_no != cur.line_no
                or nxt.rect.x0 < cur.rect.x0
            )
            if is_line_end:
                page_tokens.append(
                    _PageWordToken(
                        norm=cur.norm + nxt.norm,
                        rects=(cur.rect, nxt.rect),
                    )
                )
                idx += 2
                continue
        page_tokens.append(_PageWordToken(norm=cur.norm, rects=(cur.rect,)))
        idx += 1

    positions: dict[str, list[int]] = {}
    for pos, token in enumerate(page_tokens):
        positions.setdefault(token.norm, []).append(pos)
    return page_tokens, positions


def _lcs_length(q_pos: dict[str, list[int]], window_norms: list[str]) -> int:
    tails: list[int] = []
    for norm in window_norms:
        indices = q_pos.get(norm)
        if not indices:
            continue
        for qi in indices:
            pos = bisect_left(tails, qi)
            if pos == len(tails):
                tails.append(qi)
            else:
                tails[pos] = qi
    return len(tails)


def _locate_exact(
    page: pymupdf.Page, bounds: pymupdf.Rect, needle: str
) -> list[PageRegion]:
    cleaned = _clean_quote_text(needle)
    if not cleaned:
        return []
    flags = (
        pymupdf.TEXTFLAGS_SEARCH
        | pymupdf.TEXT_DEHYPHENATE
        | getattr(pymupdf, "TEXT_IGNORECASE", 0)
    )
    rects = page.search_for(cleaned, flags=flags)
    if not rects:
        return []
    merged = _merge_line_rects(list(rects))
    regions: list[PageRegion] = []
    for rect in merged:
        region = _rect_to_region(rect, bounds)
        if region is not None:
            regions.append(region)
    return regions


def _locate_by_words(
    page_tokens: list[_PageWordToken],
    positions: dict[str, list[int]],
    bounds: pymupdf.Rect,
    text: str,
) -> list[PageRegion]:
    q_tokens = _tokenize_quote(text)
    q_len = len(q_tokens)
    if q_len < _MIN_WORDS_MATCH_TOKENS or not page_tokens:
        return []

    q_counts: dict[str, int] = {}
    q_pos: dict[str, list[int]] = {}
    for qi, tok in enumerate(q_tokens):
        q_counts[tok] = q_counts.get(tok, 0) + 1
        q_pos.setdefault(tok, []).append(qi)
    for indices in q_pos.values():
        indices.reverse()

    max_edge_skip = min(3, math.floor(q_len * (1.0 - _MIN_WORDS_COVERAGE)))
    anchor_pairs: list[tuple[int, int]] = [(0, q_len - 1)]
    for total_skip in range(1, max_edge_skip + 1):
        for left_skip in range(total_skip + 1):
            right_skip = total_skip - left_skip
            qa_start = left_skip
            qa_end = q_len - 1 - right_skip
            if qa_end - qa_start + 1 >= 2:
                anchor_pairs.append((qa_start, qa_end))

    best_score: tuple[float, int] | None = None
    best_span: tuple[int, int] | None = None
    total_tokens = len(page_tokens)

    for qa_start, qa_end in anchor_pairs:
        start_list = positions.get(q_tokens[qa_start])
        end_list = positions.get(q_tokens[qa_end])
        if not start_list or not end_list:
            continue

        anchor_span = qa_end - qa_start + 1
        min_span = max(2, math.floor(anchor_span * 0.7))
        max_span = max(min_span, math.ceil(anchor_span * 1.45))

        for s in start_list:
            lo_e = s + min_span - 1
            hi_e = min(total_tokens - 1, s + max_span - 1)
            if lo_e > hi_e:
                continue
            left_idx = bisect_left(end_list, lo_e)
            right_idx = bisect_right(end_list, hi_e)
            for e in end_list[left_idx:right_idx]:
                w_counts: dict[str, int] = {}
                for idx in range(s, e + 1):
                    norm = page_tokens[idx].norm
                    if norm in q_counts:
                        w_counts[norm] = w_counts.get(norm, 0) + 1
                upper_bound = sum(
                    min(q_counts[tok], count) for tok, count in w_counts.items()
                )
                if upper_bound / q_len < _MIN_WORDS_COVERAGE:
                    continue

                window_norms = [page_tokens[idx].norm for idx in range(s, e + 1)]
                matched = _lcs_length(q_pos, window_norms)
                coverage = matched / q_len
                if coverage < _MIN_WORDS_COVERAGE:
                    continue

                score = (coverage, -(e - s + 1))
                if best_score is None or score > best_score:
                    best_score = score
                    best_span = (s, e)

        if best_span is not None:
            break

    if best_span is None:
        return []

    best_s, best_e = best_span
    matched_rects: list[pymupdf.Rect] = []
    for idx in range(best_s, best_e + 1):
        matched_rects.extend(page_tokens[idx].rects)

    merged = _merge_line_rects(matched_rects)
    regions: list[PageRegion] = []
    for rect in merged:
        region = _rect_to_region(rect, bounds)
        if region is not None:
            regions.append(region)
    return regions


def _extract_clauses(text: str) -> list[str]:
    seen: set[str] = set()
    clauses: list[str] = []
    for part in _CLAUSE_SPLIT_RE.split(text):
        cleaned = _clean_quote_text(part)
        if len(cleaned) < _MIN_CLAUSE_LENGTH or cleaned in seen:
            continue
        seen.add(cleaned)
        clauses.append(cleaned)
    clauses.sort(key=len, reverse=True)
    return clauses[:2]


def locate_pdf_quote(
    data: bytes,
    page_number: int,
    *,
    quote: str | None = None,
    fallback_text: str | None = None,
    box: str | None = None,
    quad: str | None = None,
) -> PageLocationResult:
    with _open_pdf_document(data) as document:
        page_count = int(document.page_count)
        if not 1 <= page_number <= page_count:
            raise IndexError("PDF page does not exist.")
        page = document[page_number - 1]
        bounds = page.rect
        width = float(bounds.width)
        height = float(bounds.height)

        if box is not None and box != "":
            region = parse_page_region(box, quad)
            return PageLocationResult(
                page=page_number,
                page_count=page_count,
                width=width,
                height=height,
                strategy="box",
                matches=[region],
            )

        exact_needle = _clean_quote_text(quote) if quote else ""
        if exact_needle:
            exact_matches = _locate_exact(page, bounds, exact_needle)
            if exact_matches:
                return PageLocationResult(
                    page=page_number,
                    page_count=page_count,
                    width=width,
                    height=height,
                    strategy="exact",
                    matches=exact_matches,
                )

        word_index: tuple[list[_PageWordToken], dict[str, list[int]]] | None = None

        def get_word_index() -> tuple[list[_PageWordToken], dict[str, list[int]]]:
            nonlocal word_index
            if word_index is None:
                word_index = _build_page_word_index(page)
            return word_index

        if exact_needle:
            page_tokens, positions = get_word_index()
            word_matches = _locate_by_words(page_tokens, positions, bounds, exact_needle)
            if word_matches:
                return PageLocationResult(
                    page=page_number,
                    page_count=page_count,
                    width=width,
                    height=height,
                    strategy="words",
                    matches=word_matches,
                )

        clause_sources = [source for source in (quote, fallback_text) if source]
        for source in clause_sources:
            for clause in _extract_clauses(source):
                if clause != exact_needle:
                    clause_exact = _locate_exact(page, bounds, clause)
                    if clause_exact:
                        return PageLocationResult(
                            page=page_number,
                            page_count=page_count,
                            width=width,
                            height=height,
                            strategy="clause",
                            matches=clause_exact,
                        )
                if clause != exact_needle or not exact_needle:
                    page_tokens, positions = get_word_index()
                    clause_words = _locate_by_words(
                        page_tokens, positions, bounds, clause
                    )
                    if clause_words:
                        return PageLocationResult(
                            page=page_number,
                            page_count=page_count,
                            width=width,
                            height=height,
                            strategy="clause",
                            matches=clause_words,
                        )

        return PageLocationResult(
            page=page_number,
            page_count=page_count,
            width=width,
            height=height,
            strategy="none",
            matches=[],
        )
