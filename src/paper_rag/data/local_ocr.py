"""Recognize raster pages and recover numeric tables from rules or aligned text."""

import csv
import os
import subprocess
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from io import BytesIO
from itertools import pairwise
from statistics import median

import numpy as np
import pymupdf
from numpy.typing import NDArray
from PIL import Image

from paper_rag.data.normalizer import clean_text
from paper_rag.data.ocr_preprocessing import prepare_raster
from paper_rag.data.pdf_tables import (
    TableColumns,
    find_previous_table,
    find_table_caption,
    format_table_row,
    is_table_number,
    numbered_table_caption_key,
    same_table_columns,
    same_table_headers,
    valid_table_headers,
)
from paper_rag.schemas import PaperParagraph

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
    headers: tuple[str, ...] = ()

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


def _horizontal_rules(
    dark: NDArray[np.bool_], *, edge_tolerance: int = 0
) -> list[_Grid]:
    raster_width = dark.shape[1]
    min_rule = max(48, raster_width // 12)
    horizontal = defaultdict(list)
    for y, stripe in enumerate(dark):
        edges = np.flatnonzero(np.diff(stripe, prepend=False, append=False))
        for left, right in zip(edges[::2], edges[1::2], strict=True):
            if right - left >= min_rule:
                horizontal[left, right].append(y)
    if edge_tolerance:
        # A rotated stroke can have slightly different endpoints on each
        # raster line after resampling.
        groups = {}
        for (left, right), strokes in sorted(
            horizontal.items(), key=lambda item: item[0][1] - item[0][0], reverse=True
        ):
            edge = next(
                (
                    (a, b)
                    for a, b in groups
                    if abs(a - left) <= edge_tolerance
                    and abs(b - right) <= edge_tolerance
                ),
                (left, right),
            )
            groups.setdefault(edge, []).extend(strokes)
        horizontal = groups
    ranges = []
    for (left, right), strokes in horizontal.items():
        if len(strokes) >= 3 and len(rows := _stroke_centers(np.unique(strokes))) >= 3:
            ranges.append(_Grid((int(left), int(right - 1)), rows))
    return ranges


def _grids(
    dark: NDArray[np.bool_], ranges: list[_Grid], *, edge_tolerance: int = 3
) -> list[_Grid]:
    """Find continuous vertical rules that meet the horizontal rules."""
    raster_width = dark.shape[1]
    grids = set()
    for region in ranges:
        left, right = region.columns
        x0 = max(0, left - edge_tolerance + 1)
        x1 = min(raster_width, right + edge_tolerance)
        columns = ()
        band = []
        for top, bottom in pairwise(region.rows):
            ink = dark[top : bottom + 1, x0:x1]
            positions = np.flatnonzero(np.mean(ink, axis=0) >= 0.92) + x0
            edges = _stroke_centers(positions)
            valid = (
                bottom - top >= 12
                and 3 <= len(edges) <= 32
                and abs(left - edges[0]) <= edge_tolerance
                and abs(right - edges[-1]) <= edge_tolerance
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
    pixels: NDArray[np.uint8], grids: list[_Grid], horizontal: list[_Grid], pad: int
) -> bytes:
    """Erase only the detected rules in the OCR input, preserving original pixels."""
    cleaned = pixels.copy()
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


def _ocr_png(
    image: Image.Image, grids: list[_Grid], horizontal: list[_Grid], pad: int
) -> bytes:
    if grids or horizontal:
        return _without_grid_rules(np.asarray(image), grids, horizontal, pad)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _require_numeric_agreement(
    words: list[_Word], original: list[_Word]
) -> list[_Word]:
    matches = defaultdict(list)
    for word in original:
        if word.confidence >= 50:
            matches[word.text].append(word.center)
    checked = []
    for word in words:
        left, top, right, bottom = word.box
        if any(char.isdecimal() for char in word.text) and not any(
            left <= x <= right and top <= y <= bottom for x, y in matches[word.text]
        ):
            word = replace(word, confidence=0)
        checked.append(word)
    return checked


def _check_enhanced_words(
    words: list[_Word], comparison: bytes, *, sparse: bool
) -> list[_Word]:
    try:
        original = _recognize(comparison, sparse=sparse)
    except OCRError:
        original = []
    return _require_numeric_agreement(words, original)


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


def _word_height(word: _Word) -> int:
    return word.box[3] - word.box[1]


@dataclass(frozen=True)
class _NumericRow:
    label: list[_Word]
    cells: list[_Word]

    @property
    def center(self) -> float:
        return median(word.center[1] for word in self.cells)

    @property
    def words(self) -> list[_Word]:
        return [*self.label, *self.cells]

    @property
    def trusted(self) -> bool:
        return all(word.confidence >= _MIN_CONFIDENCE for word in self.words)

    @property
    def vertical_bounds(self) -> tuple[int, int]:
        if self.trusted:
            return min(word.box[1] for word in self.words), max(
                word.box[3] for word in self.words
            )
        # Uncertain glyph boxes can overlap other rows. Only their typical
        # numeric baseline contributes to the layout, never their values.
        return (
            round(median(word.box[1] for word in self.cells)),
            round(median(word.box[3] for word in self.cells)),
        )


def _has_numeric_layout(word: _Word) -> bool:
    text = word.text
    return (
        is_table_number(text)
        or text in {"-", "–", "—"}
        or (
            word.confidence < _MIN_CONFIDENCE
            and any(char.isdecimal() for char in text)
            and all(char.isdecimal() or char in ",.:+-%−" for char in text)
        )
    )


def _numeric_row(words: list[_Word]) -> _NumericRow | None:
    ordered = sorted(words, key=lambda word: word.center[0])
    split = len(ordered)
    while split and _has_numeric_layout(ordered[split - 1]):
        split -= 1
    if (
        not 2 <= len(ordered) - split <= 31
        or not split
        or not any(char.isalpha() for word in ordered[:split] for char in word.text)
        or not any(is_table_number(word.text) for word in ordered[split:])
    ):
        return None
    return _NumericRow(ordered[:split], ordered[split:])


def _same_layout(
    first: _NumericRow, previous: _NumericRow, current: _NumericRow
) -> bool:
    if len(current.cells) != len(first.cells):
        return False
    height = median(_word_height(word) for word in first.cells)
    pitch = min(b.center[0] - a.center[0] for a, b in pairwise(first.cells))
    tolerance = min(0.24 * pitch, height)
    return current.center - previous.center <= 4.2 * height and all(
        min(abs(a.center[0] - b.center[0]), abs(a.box[2] - b.box[2])) <= tolerance
        for a, b in zip(first.cells, current.cells, strict=True)
    )


def _phrases(words: list[_Word]) -> list[list[_Word]]:
    if not words:
        return []
    max_space = 0.7 * median(map(_word_height, words))
    groups: list[list[_Word]] = []
    for word in sorted(words, key=lambda item: item.box[0]):
        if not groups or word.box[0] - groups[-1][-1].box[2] > max_space:
            groups.append([])
        groups[-1].append(word)
    return groups


def _group_labels(
    parents: list[list[_Word]],
    leaves: list[str],
    axes: list[float],
    edges: tuple[int, ...],
) -> list[str]:
    names = []
    start = 0
    tolerance = min(b - a for a, b in pairwise(axes)) / 4
    for phrase in parents:
        left, right = phrase[0].box[0], phrase[-1].box[2]
        stops = [
            stop
            for stop in range(start + 1, len(leaves) + 1)
            if abs((axes[start] + axes[stop - 1]) / 2 - (left + right) / 2) <= tolerance
            and edges[start] - tolerance <= left
            and right <= edges[stop] + tolerance
        ]
        if len(stops) != 1:
            return []
        stop = stops[0]
        parent = _words_text(phrase)
        names.extend(f"{parent} / {leaf}" for leaf in leaves[start:stop])
        start = stop
    return names if start == len(leaves) and len(parents) < len(leaves) else []


def _layout_headers(
    above: list[list[_Word]],
    cols: tuple[int, ...],
    axes: list[float],
    first: _NumericRow,
) -> tuple[list[str], list[_Word]] | None:
    height = median(_word_height(word) for word in first.cells)
    above = [
        [word for word in row if cols[0] <= word.center[0] < cols[-1]] for row in above
    ]
    above = [row for row in above if row]
    if (
        not above
        or first.center - median(word.center[1] for word in above[-1]) > 4.2 * height
    ):
        return None
    leaf = above[-1]
    if any(word.confidence < _MIN_CONFIDENCE for word in leaf):
        return None
    stub, *leaves = _values_in_columns(cols, leaf)
    if not all(leaves) or any(is_table_number(value) for value in leaves):
        return None
    used = leaf.copy()
    i = len(above) - 2
    if (
        not stub
        and i >= 0
        and leaf[0].center[1] - median(word.center[1] for word in above[i])
        <= 2.2 * height
        and all(word.center[0] < cols[1] for word in above[i])
    ):
        if any(word.confidence < _MIN_CONFIDENCE for word in above[i]):
            return None
        stub = _words_text(above[i])
        used.extend(above[i])
        i -= 1
    if (
        i >= 0
        and min(word.center[1] for word in used)
        - median(word.center[1] for word in above[i])
        <= 2.2 * height
    ):
        parents = _phrases([word for word in above[i] if word.center[0] >= cols[1]])
        if parents:
            groups = _group_labels(parents, leaves, axes, cols[1:])
            if groups:
                if any(
                    word.confidence < _MIN_CONFIDENCE
                    for phrase in parents
                    for word in phrase
                ):
                    return None
                if not stub:
                    stub_words = [word for word in above[i] if word.center[0] < cols[1]]
                    if any(word.confidence < _MIN_CONFIDENCE for word in stub_words):
                        return None
                    stub = _words_text(stub_words)
                used.extend(above[i])
                leaves = groups
    headers = [stub, *leaves]
    return (headers, used) if valid_table_headers(headers) else None


def _body_grid(body: list[_NumericRow], width: int, height: int) -> _Grid | None:
    if sum(row.trusted for row in body) < 2:
        return None
    digits = list(zip(*(row.cells for row in body), strict=True))
    spans = [
        (
            min(word.box[0] for row in body for word in row.label),
            max(word.box[2] for row in body for word in row.label),
        ),
        *(
            (min(word.box[0] for word in cell), max(word.box[2] for word in cell))
            for cell in digits
        ),
    ]
    if any(right >= left for (_, right), (left, _) in pairwise(spans)):
        return None
    padding = round(median(_word_height(word) for word in body[0].cells) * 1.3)
    columns = (
        max(0, spans[0][0] - padding),
        *((a + b) // 2 for (_, a), (b, _) in pairwise(spans)),
        min(width, spans[-1][1] + padding),
    )
    row_boxes = [row.vertical_bounds for row in body]
    if any(a >= b for (_, a), (b, _) in pairwise(row_boxes)):
        return None
    return _Grid(
        columns,
        (
            row_boxes[0][0],
            *((a + b) // 2 for (_, a), (b, _) in pairwise(row_boxes)),
            min(height, row_boxes[-1][1] + max(1, padding // 3)),
        ),
    )


def _grid_from_text(
    above: list[list[_Word]], body: list[_NumericRow], width: int, height: int
) -> _Grid | None:
    grid = _body_grid(body, width, height)
    if grid is None:
        return None
    axes = [
        median(word.center[0] for word in cell)
        for cell in zip(*(row.cells for row in body), strict=True)
    ]
    heading = _layout_headers(above, grid.columns, axes, body[0])
    if not heading:
        return None
    headers, header_words = heading
    header_bottom = max(word.box[3] for word in header_words)
    if header_bottom >= grid.rows[0]:
        return None
    return replace(
        grid,
        rows=(
            min(word.box[1] for word in header_words),
            (header_bottom + grid.rows[0]) // 2,
            *grid.rows[1:],
        ),
        headers=tuple(headers),
    )


def _numeric_runs(
    words: list[_Word],
) -> Iterator[tuple[list[list[_Word]], list[_NumericRow]]]:
    rows = _text_rows(words)
    run: list[_NumericRow] = []
    start = 0
    for i, row in enumerate([*rows, []]):
        numeric = _numeric_row(row)
        if run and (numeric is None or not _same_layout(run[0], run[-1], numeric)):
            if len(run) >= 2:
                yield rows[max(0, start - 3) : start], run
            run = []
        if numeric is not None:
            if not run:
                start = i
            run.append(numeric)


def _aligned_text_grids(words: list[_Word], width: int, height: int) -> list[_Grid]:
    return [
        grid
        for above, body in _numeric_runs(words)
        if (grid := _grid_from_text(above, body, width, height)) is not None
    ]


def _column_gutters(words: list[_Word]) -> list[int]:
    if not words:
        return []
    min_gap = max(12, 1.8 * median(map(_word_height, words)))
    gaps = []
    occupied_right = 0
    for word in sorted(words, key=lambda item: item.box[0]):
        left, _, right, _ = word.box
        if occupied_right and left - occupied_right >= min_gap:
            gaps.append((left - occupied_right, (left + occupied_right) // 2))
        occupied_right = max(occupied_right, right)
    return [center for _, center in sorted(gaps, reverse=True)]


def _captioned_numeric_band(
    words: list[_Word],
) -> tuple[tuple[bool, str], float, float] | None:
    rows = _text_rows(words)
    captions = {
        key
        for row in rows
        if (key := numbered_table_caption_key(_words_text(row))) is not None
    }
    if len(captions) != 1:
        return None
    numeric = [_numeric_row(row) for row in rows]
    pairs = [
        (a.center, b.center)
        for a, b in pairwise(numeric)
        if a is not None and b is not None and _same_layout(a, a, b)
    ]
    if not pairs:
        return None
    return captions.pop(), pairs[0][0], pairs[-1][1]


@dataclass(frozen=True)
class _TableRegion:
    left: int
    right: int
    words: list[_Word]
    grids: list[_Grid]


def _split_table_regions(
    region: _TableRegion, width: int, height: int
) -> list[_TableRegion]:
    # A gutter needs independently aligned tables on either side. A
    # separately numbered neighbor may have an unreadable header.
    split = None
    for gutter in _column_gutters(region.words):
        left = [word for word in region.words if word.box[2] <= gutter]
        right = [word for word in region.words if word.box[0] >= gutter]
        left_grids = _aligned_text_grids(left, width, height)
        right_grids = _aligned_text_grids(right, width, height)
        candidates = (
            _TableRegion(region.left, gutter, left, left_grids),
            _TableRegion(gutter, region.right, right, right_grids),
        )
        if any(
            a.rows[0] < b.rows[-1] and b.rows[0] < a.rows[-1]
            for a in left_grids
            for b in right_grids
        ):
            split = candidates
            break
        if split is None and (left_grids or right_grids):
            a = _captioned_numeric_band(left)
            b = _captioned_numeric_band(right)
            if a and b and a[0] != b[0] and a[1] < b[2] and b[1] < a[2]:
                split = candidates
    if split is None:
        return [region]
    left_region, right_region = split
    return [
        *_split_table_regions(left_region, width, height),
        *_split_table_regions(right_region, width, height),
    ]


def _text_regions(words: list[_Word], width: int, height: int) -> list[_TableRegion]:
    return _split_table_regions(
        _TableRegion(0, width, words, _aligned_text_grids(words, width, height)),
        width,
        height,
    )


def _recognize_table_region(png: bytes, region: _TableRegion) -> list[_Word]:
    with Image.open(BytesIO(png)) as image:
        crop = image.crop((region.left, 0, region.right, image.height))
    scale = min(1.5, _MAX_RENDER_EDGE / max(crop.size))
    size = (round(crop.width * scale), round(crop.height * scale))
    revised = _ocr_png(crop.resize(size, Image.Resampling.LANCZOS), [], [], 0)
    try:
        words = _recognize(revised, sparse=True)
    except OCRError:
        return []
    x_scale, y_scale = crop.width / size[0], crop.height / size[1]
    return [
        replace(
            word,
            box=(
                region.left + round(word.box[0] * x_scale),
                round(word.box[1] * y_scale),
                region.left + round(word.box[2] * x_scale),
                round(word.box[3] * y_scale),
            ),
        )
        for word in words
    ]


def _caption_lines(words: list[_Word]) -> list[list[_Word]]:
    ordered = sorted(words, key=lambda word: word.box[0])
    lines = []
    start = 0
    for i, (left, right) in enumerate(pairwise(ordered), 1):
        if (
            right.text.casefold() in {"table", "appendix"}
            and right.box[0] - left.box[2] >= 1.8 * _word_height(right)
            and numbered_table_caption_key(_words_text(ordered[i:])) is not None
        ):
            lines.append(ordered[start:i])
            start = i
    return [*lines, ordered[start:]]


def _has_neighboring_row_label(words: list[_Word], boundary: int) -> bool:
    label = sorted(
        (word for word in words if word.center[0] < boundary),
        key=lambda word: word.box[0],
    )
    for i, (a, b) in enumerate(pairwise(label)):
        if (
            is_table_number(a.text)
            and is_table_number(b.text)
            and b.box[0] - a.box[2] >= _word_height(b)
            and any(char.isalpha() for word in label[i + 2 :] for char in word.text)
        ):
            return True
    return False


def _table_rows(
    grid: _Grid, words: list[_Word], *, first_body: int = 1
) -> list[tuple[int, int, str]]:
    inside = [word for word in words if grid.contains(word)]
    headers = list(grid.headers) or _cell_values(
        grid, inside, grid.rows[0], grid.rows[1]
    )
    if not headers or not valid_table_headers(headers):
        return []
    evidence = []
    mixed_rows = 0
    for top, bottom in pairwise(grid.rows[first_body:]):
        if grid.headers and _has_neighboring_row_label(
            [word for word in inside if top <= word.center[1] < bottom], grid.columns[1]
        ):
            mixed_rows += 1
        cells = _cell_values(grid, inside, top, bottom)
        if (
            cells
            and all(cells)
            and (
                text := format_table_row(
                    headers, cells, numeric_columns=first_body == 0
                )
            )
        ):
            evidence.append((top, bottom, text))
    return evidence if mixed_rows < 2 else []


def _non_table_lines(
    words: list[_Word], grids: list[_Grid], scale: float
) -> list[tuple]:
    lines = defaultdict(list)
    for word in words:
        if not any(grid.contains(word) for grid in grids):
            lines[word.line].append(word)
    blocks = []
    for line in (part for group in lines.values() for part in _caption_lines(group)):
        if all(word.confidence >= _MIN_CONFIDENCE for word in line):
            blocks.append(
                (
                    min(word.box[0] for word in line) / scale,
                    min(word.box[1] for word in line) / scale,
                    max(word.box[2] for word in line) / scale,
                    max(word.box[3] for word in line) / scale,
                    _words_text(line),
                    len(blocks),
                    0,
                )
            )
    return blocks


@dataclass(frozen=True)
class _OCRTable:
    grid: _Grid
    rows: list[tuple[int, int, str]]
    caption: str = ""


def _label_tables(
    words: list[_Word],
    tables: list[_OCRTable],
    previous_tables: list[TableColumns],
    width: int,
    height: int,
    scale: float,
) -> tuple[list[_OCRTable], list[TableColumns]]:
    def box(grid: _Grid) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = grid.box
        return x0 / scale, y0 / scale, x1 / scale, y1 / scale

    grids = [table.grid for table in tables]
    blocks = _non_table_lines(words, grids, scale)
    known_boxes = [box(grid) for grid in grids]
    # A ruled grid can mistake its first data row for the header. With an
    # explicit continuation marker, reconsider that grid from the first row.
    candidates = []
    for table in tables:
        grid = table.grid
        if all(map(is_table_number, grid.headers[1:])):
            label = find_table_caption(blocks, box(grid), known_boxes, assign_once=True)
            if label and label.continued:
                continue
        candidates.append(table)
    if previous_tables:
        remaining = [
            word for word in words if not any(t.grid.contains(word) for t in candidates)
        ]
        candidates.extend(
            _OCRTable(body, [])
            for _, run in _numeric_runs(remaining)
            if (body := _body_grid(run, width, height)) is not None
        )

    boxes = [box(table.grid) for table in candidates]
    top_edge = height * 0.25
    one_near_top = sum(table.grid.rows[0] <= top_edge for table in candidates) == 1
    labeled = []
    current_tables = []
    for table, bounds in zip(candidates, boxes, strict=True):
        grid = table.grid
        label = find_table_caption(blocks, bounds, boxes, assign_once=True)
        if label is None:
            if table.rows:
                labeled.append(table)
            continue
        previous = find_previous_table(
            label, previous_tables, one_near_top and grid.rows[0] <= top_edge
        )
        geometry = grid
        if table.rows:
            body_words = [
                word
                for word in words
                if grid.contains(word) and word.center[1] >= grid.rows[1]
            ]
            body = max(
                (run for _, run in _numeric_runs(body_words)), key=len, default=[]
            )
            geometry = _body_grid(body, width, height) if body else None
        edges = (
            tuple(pairwise(x / width for x in geometry.columns))
            if geometry and len(geometry.columns) == len(grid.columns)
            else ()
        )
        if previous and (
            not edges
            or not same_table_columns(edges, previous, variable_outer_edges=True)
        ):
            previous = None
        if not table.rows:
            if previous is None:
                continue
            grid = replace(grid, headers=previous.headers)
            rows = _table_rows(grid, words, first_body=0)
            if len(rows) < 2:
                continue
            table = _OCRTable(grid, rows)
        caption = label.text
        key = label.key if not label.continued else None
        if previous and same_table_headers(grid.headers, previous):
            caption, key = previous.caption, previous.key
        labeled.append(replace(table, caption=caption))
        if key and edges:
            current_tables.append(
                TableColumns(
                    key, caption, grid.headers, edges, grid.rows[-1] >= height * 0.75
                )
            )
    return labeled, current_tables


def recognize_raster_page(
    page: pymupdf.Page, table_context: list[TableColumns] | None = None
) -> list[PaperParagraph]:
    """Recognize a displayed page and advance the optional adjacent-page table state."""
    scale = min(4, _MAX_RENDER_EDGE / max(page.rect.width, page.rect.height))
    image = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, annots=False
    )
    raster = prepare_raster(
        Image.frombytes("L", (image.width, image.height), image.samples)
    )
    width, height = raster.image.size
    resampled = raster.to_original is not None
    # Projective resampling can lighten thin ruling lines between pixels.
    dark = np.asarray(raster.image) < (165 if raster.perspective_corrected else 110)
    ranges = _horizontal_rules(dark, edge_tolerance=6 if resampled else 0)
    grids = _grids(dark, ranges, edge_tolerance=6 if resampled else 3)
    horizontal = [
        region for region in ranges if not any(region.overlaps(grid) for grid in grids)
    ]
    padding = 6 if resampled else 4
    png = _ocr_png(raster.image, grids, horizontal, padding)
    words = _recognize(png, sparse=bool(ranges))
    if ranges:
        words = _confirm_table_words(png, words, ranges, width, height)
    comparison = None
    if raster.comparison is not None:
        comparison = _ocr_png(raster.comparison, grids, horizontal, padding)
        words = _check_enhanced_words(words, comparison, sparse=bool(ranges))
    for region in sorted(horizontal, key=lambda item: (item.rows[0], item.columns[0])):
        if not any(region.overlaps(grid) for grid in grids):
            inferred = _aligned_number_grid(region, words)
            if inferred:
                grids.append(inferred)
    regions = _text_regions(words, width, height)
    if (
        not ranges
        and not any(region.grids for region in regions)
        and sum(is_table_number(w.text) for w in words) >= 4
    ):
        try:
            sparse_words = _recognize(png, sparse=True)
        except OCRError:
            sparse_words = []
        if comparison is not None and sparse_words:
            sparse_words = _check_enhanced_words(sparse_words, comparison, sparse=True)
        sparse_regions = _text_regions(sparse_words, width, height)
        if any(region.grids for region in sparse_regions):
            words = sparse_words
            regions = sparse_regions
    inferred = [grid for region in regions for grid in region.grids]
    if len(regions) > 1:
        for region in regions:
            if region.grids or any(
                region.left <= grid.columns[0] and grid.columns[-1] <= region.right
                for grid in grids
            ):
                continue
            local = _require_numeric_agreement(
                _recognize_table_region(png, region), region.words
            )
            recovered = [
                g
                for g in _aligned_text_grids(local, width, height)
                if _table_rows(g, local)
            ]
            if recovered:
                inferred.extend(recovered)
                words = [
                    *[
                        word
                        for word in words
                        if not any(g.contains(word) for g in recovered)
                    ],
                    *[
                        word
                        for word in local
                        if any(g.contains(word) for g in recovered)
                    ],
                ]
    for grid in inferred:
        groups = any(" / " in header for header in grid.headers)
        if groups:
            grids = [other for other in grids if not grid.overlaps(other)]
        if not any(grid.overlaps(other) for other in grids):
            grids.append(grid)
    tables = []
    for grid in grids:
        rows = _table_rows(grid, words)
        if rows:
            headers = grid.headers or tuple(
                _cell_values(
                    grid,
                    [word for word in words if grid.contains(word)],
                    *grid.rows[:2],
                )
            )
            tables.append(_OCRTable(replace(grid, headers=headers), rows))
    tables, current_tables = _label_tables(
        words, tables, table_context or [], width, height, scale
    )
    paragraphs = [
        PaperParagraph(paragraph_index=i, text=block[4])
        for i, block in enumerate(
            _non_table_lines(words, [table.grid for table in tables], scale)
        )
    ]
    for table in tables:
        for top, bottom, text in table.rows:
            paragraphs.append(
                PaperParagraph(
                    paragraph_index=len(paragraphs),
                    text=f"{table.caption}\n{text}" if table.caption else text,
                    kind="table",
                    table_row_region=raster.row_region(
                        table.grid.columns[0], top, table.grid.columns[-1], bottom
                    ),
                )
            )
    if table_context is not None:
        table_context[:] = current_tables
    return paragraphs
