"""Recognize raster pages and extract rows from complete, ruled grids."""

import csv
import os
import subprocess
from collections import defaultdict
from dataclasses import dataclass, replace
from io import BytesIO
from itertools import pairwise
from statistics import median

import numpy as np
import pymupdf
from numpy.typing import NDArray
from PIL import Image

from paper_rag.data.normalizer import clean_text
from paper_rag.data.pdf_tables import (
    find_table_caption,
    format_table_row,
    valid_table_headers,
)
from paper_rag.schemas import PageRegion, PaperParagraph

_MIN_CONFIDENCE = 75
_MAX_RENDER_EDGE = 2400


class OCRError(ValueError):
    """A raster page could not be recognized by the local OCR engine."""


class OCRUnavailable(OCRError):
    """The optional OCR executable is missing."""


@dataclass(frozen=True)
class _Word:
    text: str
    box: tuple[int, int, int, int]
    line: tuple[str, str, str]
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        left, top, right, bottom = self.box
        return (left + right) / 2, (top + bottom) / 2


@dataclass(frozen=True)
class _Grid:
    columns: tuple[int, ...]
    rows: tuple[int, ...]

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.columns[0], self.rows[0], self.columns[-1], self.rows[-1]

    def contains(self, word: _Word) -> bool:
        x, y = word.center
        left, top, right, bottom = self.box
        return left <= x < right and top <= y < bottom

    def overlaps(self, other: "_Grid") -> bool:
        left, top, right, bottom = self.box
        x0, y0, x1, y1 = other.box
        return left < x1 and x0 < right and top < y1 and y0 < bottom


def _recognize(png: bytes, *, sparse: bool) -> list[_Word]:
    languages = os.environ.get("PAPERPILOT_OCR_LANGUAGES", "").strip() or "eng"
    try:
        output = subprocess.run(
            [
                "tesseract",
                "stdin",
                "stdout",
                "-l",
                languages,
                "--psm",
                "11" if sparse else "3",
                "tsv",
            ],
            input=png,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=45,
        ).stdout
    except FileNotFoundError as exc:
        raise OCRUnavailable("识别扫描页需要安装本地 Tesseract。") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise OCRError(
            "本地 OCR 未能完成。请检查 Tesseract 和已安装的语言数据后重试。"
        ) from exc

    words = []
    try:
        lines = csv.DictReader(
            output.decode("utf-8").splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE
        )
        for item in lines:
            if item["level"] != "5" or not (text := clean_text(item["text"])):
                continue
            left, top, width, height = (
                int(item[key]) for key in ("left", "top", "width", "height")
            )
            words.append(
                _Word(
                    text,
                    (left, top, left + width, top + height),
                    (item["block_num"], item["par_num"], item["line_num"]),
                    float(item["conf"]),
                )
            )
    except (KeyError, UnicodeError, TypeError, ValueError) as exc:
        raise OCRError("本地 OCR 返回了无法读取的结果。") from exc
    return words


def _stroke_centers(indices: NDArray[np.intp]) -> tuple[int, ...]:
    if not indices.size:
        return ()
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    return tuple(
        int((stroke[0] + stroke[-1]) // 2) for stroke in np.split(indices, breaks)
    )


def _horizontal_rules(dark: NDArray[np.bool_]) -> list[_Grid]:
    raster_width = dark.shape[1]
    min_rule = max(48, raster_width // 12)
    horizontal = defaultdict(list)
    for y, stripe in enumerate(dark):
        edges = np.flatnonzero(np.diff(stripe, prepend=False, append=False))
        for left, right in zip(edges[::2], edges[1::2], strict=True):
            if right - left >= min_rule:
                horizontal[left, right].append(y)
    ranges = []
    for (left, right), strokes in horizontal.items():
        if len(strokes) >= 3 and len(rows := _stroke_centers(np.asarray(strokes))) >= 3:
            ranges.append(_Grid((int(left), int(right - 1)), rows))
    return ranges


def _grids(dark: NDArray[np.bool_], ranges: list[_Grid]) -> list[_Grid]:
    """Find continuous vertical rules that meet the horizontal rules."""
    raster_width = dark.shape[1]
    grids = set()
    for region in ranges:
        left, right = region.columns
        x0 = max(0, left - 2)
        x1 = min(raster_width, right + 3)
        columns = ()
        band = []
        for top, bottom in pairwise(region.rows):
            ink = dark[top : bottom + 1, x0:x1]
            positions = np.flatnonzero(np.mean(ink, axis=0) >= 0.92) + x0
            edges = _stroke_centers(positions)
            valid = (
                bottom - top >= 12
                and 3 <= len(edges) <= 32
                and abs(left - edges[0]) <= 3
                and abs(right - edges[-1]) <= 3
                and min(np.diff(edges)) >= 12
            )
            if not valid or edges != columns:
                if len(band) >= 3:
                    grids.add(_Grid(columns, tuple(band)))
                columns = edges
                band = [top, bottom] if valid else []
            else:
                band.extend([bottom] if band else [top, bottom])
        if len(band) >= 3:
            grids.add(_Grid(columns, tuple(band)))
    return sorted(
        grids, key=lambda grid: (grid.rows[0], grid.columns[0], grid.rows, grid.columns)
    )


def _words_text(words: list[_Word]) -> str:
    return clean_text(
        " ".join(word.text for word in sorted(words, key=lambda word: word.box[0]))
    )


def _without_grid_rules(
    pixels: NDArray[np.uint8], grids: list[_Grid], horizontal: list[_Grid]
) -> bytes:
    """Erase only the detected rules in the OCR input, preserving original pixels."""
    cleaned = pixels.copy()
    pad = 4
    for grid in [*grids, *horizontal]:
        left, _, right, _ = grid.box
        for y in grid.rows:
            cleaned[
                max(0, y - pad) : y + pad + 1, max(0, left - pad) : right + pad + 1
            ] = 255
    for grid in grids:
        _, top, _, bottom = grid.box
        for x in grid.columns:
            cleaned[
                max(0, top - pad) : bottom + pad + 1, max(0, x - pad) : x + pad + 1
            ] = 255
    height, width = cleaned.shape
    return pymupdf.Pixmap(
        pymupdf.csGRAY, width, height, cleaned.tobytes(), False
    ).tobytes("png")


def _confirm_table_words(
    png: bytes, words: list[_Word], regions: list[_Grid], width: int, height: int
) -> list[_Word]:
    if max(width, height) <= 1600 or not any(
        word.confidence < _MIN_CONFIDENCE
        and any(region.contains(word) for region in regions)
        for word in words
    ):
        return words
    factor = 1600 / max(width, height)
    smaller = BytesIO()
    with Image.open(BytesIO(png)) as image:
        size = (max(1, round(width * factor)), max(1, round(height * factor)))
        image.resize(size, Image.Resampling.LANCZOS).save(smaller, format="PNG")
    try:
        alternate = _recognize(smaller.getvalue(), sparse=True)
    except OCRError:
        return words

    confirmed = defaultdict(list)
    for word in alternate:
        if word.confidence >= _MIN_CONFIDENCE:
            x, y = word.center
            confirmed[word.text].append((x * width / size[0], y * height / size[1]))
    result = []
    for word in words:
        left, top, right, bottom = word.box
        if word.confidence < _MIN_CONFIDENCE and any(
            left <= x <= right and top <= y <= bottom for x, y in confirmed[word.text]
        ):
            # Keep the transcription and geometry of the first pass. The
            # second pass confirms only a matching word in the same position.
            word = replace(word, confidence=_MIN_CONFIDENCE)
        result.append(word)
    return result


def _cell_values(grid: _Grid, words: list[_Word], top: int, bottom: int) -> list[str]:
    row = [word for word in words if top <= word.center[1] < bottom]
    if any(word.confidence < _MIN_CONFIDENCE for word in row):
        return []
    return _values_in_columns(grid.columns, row)


def _values_in_columns(columns: tuple[int, ...], row: list[_Word]) -> list[str]:
    return [
        _words_text([word for word in row if left <= word.center[0] < right])
        for left, right in pairwise(columns)
    ]


def _text_rows(words: list[_Word]) -> list[list[_Word]]:
    if not words:
        return []
    tolerance = max(3, 0.45 * median(word.box[3] - word.box[1] for word in words))
    rows: list[list[_Word]] = []
    for word in sorted(words, key=lambda item: item.center[1]):
        if not rows or word.center[1] - rows[-1][0].center[1] > tolerance:
            rows.append([])
        rows[-1].append(word)
    return rows


def _aligned_number_grid(region: _Grid, words: list[_Word]) -> _Grid | None:
    """Infer columns only when the heading and repeated numeric rows agree."""
    inside = [word for word in words if region.contains(word)]
    first_rule, header_rule = region.rows[:2]
    header_rows = _text_rows([word for word in inside if word.center[1] < header_rule])
    if len(header_rows) != 1:
        return None
    heading = sorted(header_rows[0], key=lambda word: word.box[0])
    if len(heading) < 2 or any(
        word.confidence < _MIN_CONFIDENCE
        or not any(char.isalpha() for char in word.text)
        for word in heading
    ):
        return None
    if any(left.box[2] >= right.box[0] for left, right in pairwise(heading)):
        return None
    headers = [word.text for word in heading]
    if not valid_table_headers(headers):
        return None
    separators = [
        (left.box[2] + right.box[0]) // 2 for left, right in pairwise(heading)
    ]
    columns = (region.columns[0], *separators, region.columns[-1])
    row_rules = [first_rule, header_rule]
    confirmed = 0
    for top, bottom in pairwise(region.rows[1:]):
        rows = _text_rows([word for word in inside if top <= word.center[1] < bottom])
        centers = [median(word.center[1] for word in row) for row in rows]
        row_rules.extend([*(round((a + b) / 2) for a, b in pairwise(centers)), bottom])
        for row in rows:
            if any(word.confidence < _MIN_CONFIDENCE for word in row):
                continue
            values = _values_in_columns(columns, row)
            if not format_table_row(headers, values, numeric_columns=True):
                return None
            confirmed += 1
    return _Grid(columns, tuple(row_rules)) if confirmed >= 2 else None


def recognize_raster_page(page: pymupdf.Page) -> list[PaperParagraph]:
    """Recognize the displayed page, so row coordinates also work after rotation."""
    scale = min(4, _MAX_RENDER_EDGE / max(page.rect.width, page.rect.height))
    image = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, annots=False
    )
    pixels = np.frombuffer(image.samples, dtype=np.uint8).reshape(
        image.height, image.width
    )
    dark = pixels < 110
    ranges = _horizontal_rules(dark)
    grids = _grids(dark, ranges)
    horizontal = [
        region for region in ranges if not any(region.overlaps(grid) for grid in grids)
    ]
    png = (
        _without_grid_rules(pixels, grids, horizontal)
        if ranges
        else image.tobytes("png")
    )
    words = _recognize(png, sparse=bool(ranges))
    if ranges:
        words = _confirm_table_words(png, words, ranges, image.width, image.height)
    for region in sorted(horizontal, key=lambda item: (item.rows[0], item.columns[0])):
        if not any(region.overlaps(grid) for grid in grids):
            inferred = _aligned_number_grid(region, words)
            if inferred:
                grids.append(inferred)
    lines = defaultdict(list)
    for word in words:
        if not any(grid.contains(word) for grid in grids):
            lines[word.line].append(word)

    paragraphs = []
    blocks = []
    for line in lines.values():
        if all(word.confidence >= _MIN_CONFIDENCE for word in line):
            text = _words_text(line)
            paragraphs.append(
                PaperParagraph(paragraph_index=len(paragraphs), text=text)
            )
            blocks.append(
                (
                    min(word.box[0] for word in line) / scale,
                    min(word.box[1] for word in line) / scale,
                    max(word.box[2] for word in line) / scale,
                    max(word.box[3] for word in line) / scale,
                    text,
                    len(blocks),
                    0,
                )
            )
    boxes = [
        (left / scale, top / scale, right / scale, bottom / scale)
        for left, top, right, bottom in (grid.box for grid in grids)
    ]
    for grid, box in zip(grids, boxes, strict=True):
        inside = [word for word in words if grid.contains(word)]
        headers = _cell_values(grid, inside, grid.rows[0], grid.rows[1])
        if not headers or not valid_table_headers(headers):
            continue
        caption = find_table_caption(blocks, box, boxes, assign_once=True)
        for top, bottom in pairwise(grid.rows[1:]):
            values = _cell_values(grid, inside, top, bottom)
            if not values or not all(values):
                continue
            if text := format_table_row(headers, values):
                paragraphs.append(
                    PaperParagraph(
                        paragraph_index=len(paragraphs),
                        text=f"{caption.text}\n{text}" if caption else text,
                        kind="table",
                        table_row_region=PageRegion(
                            left=grid.columns[0] / image.width,
                            top=top / image.height,
                            right=grid.columns[-1] / image.width,
                            bottom=bottom / image.height,
                        ),
                    )
                )
    return paragraphs
