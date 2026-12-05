import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import chain, pairwise
from math import isclose

import pymupdf

from paper_rag.data.normalizer import clean_text

_CAPTION = re.compile(
    r"^(?P<appendix>Appendix\s+)?Table\s+(?P<number>\d+[a-z]?|[ivxlcdm]+)\s*"
    r"(?:(?:[.:|–—-]\s*)?(?P<continued>\(\s*continued\s*\)|continued(?=\s*(?:[:.]|$)))|[:.])",
    re.IGNORECASE,
)
_CONTINUED_FROM_PREVIOUS_PAGE = re.compile(
    r"(?:Table\s+)?continued\s+from\s+(?:the\s+)?previous\s+page", re.IGNORECASE
)
_NUMBER = re.compile(
    r"[+\-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+\-−]?\d+|%)?"
)
_PERCENT_WITH_LABEL = re.compile(r"(.+?)\s+([+\-−]?(?:\d+(?:\.\d+)?|\.\d+)%)")
Box = tuple[float, float, float, float]
CellLines = list[tuple[float, str]]


@dataclass(frozen=True)
class Word:
    x: float
    y: float
    height: float
    text: str


@dataclass(frozen=True)
class TableRow:
    text: str
    box: Box


@dataclass(frozen=True)
class TableColumns:
    key: tuple[bool, str]
    caption: str
    headers: tuple[str, ...]
    edges: tuple[tuple[float, float], ...]
    ends_near_bottom: bool


@dataclass(frozen=True)
class _Caption:
    key: tuple[bool, str] | None
    text: str
    continued: bool


def _cell_lines(cell: Box | None, words: list[Word]) -> CellLines:
    if cell is None:
        return []
    x0, y0, x1, y1 = cell
    selected = sorted(
        (word for word in words if x0 <= word.x < x1 and y0 <= word.y < y1),
        key=lambda word: word.y,
    )
    groups: list[list[Word]] = []
    for word in selected:
        if groups and word.y - groups[-1][0].y <= word.height * 0.35:
            groups[-1].append(word)
        else:
            groups.append([word])
    return [
        (
            group[0].y,
            clean_text(
                " ".join(word.text for word in sorted(group, key=lambda w: w.x))
            ),
        )
        for group in groups
    ]


def _row_cells(columns: list[CellLines]) -> list[list[str]]:
    if all(len(column) <= 1 for column in columns[1:]):
        return [[" ".join(text for _, text in column) for column in columns]]

    # A table without rules between rows can appear as one tall row. Split it
    # only if every column has the same number of vertically aligned entries.
    if len(columns[0]) < 2 or any(len(column) != len(columns[0]) for column in columns):
        return []
    rows = list(zip(*columns, strict=True))
    if any(max(y for y, _ in row) - min(y for y, _ in row) > 3 for row in rows):
        return []
    return [[text for _, text in row] for row in rows]


def _row_regions(bounds: Box, columns: list[CellLines], count: int) -> list[Box]:
    if count <= 1:
        return [bounds] * count
    # For stacked lines in one detected row, put the edges between baselines.
    centers = [
        sum(y for y, _ in line) / len(line) for line in zip(*columns, strict=True)
    ]
    x0, y0, x1, y1 = bounds
    edges = [y0, *((a + b) / 2 for a, b in pairwise(centers)), y1]
    return [(x0, top, x1, bottom) for top, bottom in pairwise(edges)]


def _caption_gap(table: Box, caption: Box) -> float:
    x0, y0, x1, y1 = caption
    overlap = min(table[2], x1) - max(table[0], x0)
    if overlap < min(table[2] - table[0], x1 - x0) / 2:
        return float("inf")
    return max(y0 - table[3], table[1] - y1, 0.0)


def find_table_caption(
    blocks: list[tuple], bbox: Box, table_boxes: list[Box], *, assign_once: bool = False
) -> _Caption | None:
    candidates = []
    for x0, y0, x1, y1, raw, _, kind in blocks:
        if kind != 0:
            continue
        text = clean_text(raw.replace("\n", " "))
        match = _CAPTION.match(text)
        if match is None and not _CONTINUED_FROM_PREVIOUS_PAGE.fullmatch(
            text.strip("().: ")
        ):
            continue

        caption_box = (x0, y0, x1, y1)
        distance = _caption_gap(bbox, caption_box)
        continued = match is None or bool(match["continued"])
        if distance > 150 or (match is None and (y1 > bbox[1] + 3 or distance > 48)):
            continue
        if (continued or assign_once) and sum(
            _caption_gap(box, caption_box) <= distance for box in table_boxes
        ) != 1:
            continue
        key = (bool(match["appendix"]), match["number"].casefold()) if match else None
        candidates.append((distance, key is None, text, _Caption(key, text, continued)))
    return min(candidates, key=lambda item: item[:3])[3] if candidates else None


def numbered_table_caption_key(text: str) -> tuple[bool, str] | None:
    if (match := _CAPTION.match(text)) is None:
        return None
    return bool(match["appendix"]), match["number"].casefold()


def find_previous_table(
    caption: _Caption | None, tables: list[TableColumns], starts_near_top: bool
) -> TableColumns | None:
    if caption is None or not caption.continued:
        return None
    if caption.key is not None:
        matches = [table for table in tables if table.key == caption.key]
    elif starts_near_top:
        matches = [table for table in tables if table.ends_near_bottom]
    else:
        return None
    return matches[0] if len(matches) == 1 else None


def _grouped_headers(
    header_boxes: list[Box | None],
    row_boxes: list[list[Box | None]],
    grid: list[list[CellLines]],
    words: list[Word],
) -> tuple[list[str], int] | None:
    """Map parent headings to leaf columns, using the first numeric body row."""
    for first_body, (boxes, cells) in enumerate(
        zip(row_boxes[:2], grid[:2], strict=True)
    ):
        if (
            cells[0]
            and any(
                _NUMBER.fullmatch(text) for column in cells[1:] for _, text in column
            )
            and all(box is not None for box in boxes)
        ):
            leaf_boxes = [box for box in boxes if box is not None]
            break
    else:
        return None

    names = [""] * len(leaf_boxes)
    found_group = False
    for header in header_boxes:
        if header is None:
            continue
        x0, y0, x1, y1 = header
        children = [
            i for i, box in enumerate(leaf_boxes) if x0 <= (box[0] + box[2]) / 2 < x1
        ]
        if not children or any(names[i] for i in children):
            return None
        lines = _cell_lines(header, words)
        if len(children) == 1 and len(lines) == 1:
            names[children[0]] = lines[0][1]
            continue
        if len(children) < 2 or len(lines) != (1 if first_body else 2):
            return None
        found_group = True
        first_line, parent = lines[0]
        if not first_body:
            y0 = (first_line + lines[1][0]) / 2
        for child in children:
            if first_body:
                leaf = grid[0][child]
            else:
                box = leaf_boxes[child]
                leaf = _cell_lines((box[0], y0, box[2], y1), words)
            if len(leaf) != 1:
                return None
            names[child] = f"{parent} / {leaf[0][1]}"

    return (names, first_body) if found_group and all(names) else None


def _header_labels(row: list[CellLines]) -> list[str]:
    positions = [cell[0][0] for cell in row if cell]
    if not positions or max(positions) - min(positions) > 3:
        return []
    if any(len(cell) > 1 for cell in row):
        return []
    return [cell[0][1] if cell else "" for cell in row]


def is_table_number(value: str) -> bool:
    return _NUMBER.fullmatch(value) is not None


def format_table_row(
    headers: tuple[str, ...] | list[str],
    cells: list[str],
    *,
    numeric_columns: bool = False,
) -> str | None:
    numbers = map(is_table_number, cells[1:])
    if not cells[0] or not (all(numbers) if numeric_columns else any(numbers)):
        return None
    if any(" | " in cell for cell in cells):
        return None
    return " | ".join(
        f"{header}: {value}"
        for header, value in zip(headers, cells, strict=True)
        if value
    )


def valid_table_headers(headers: list[str]) -> bool:
    return (
        all(headers)
        and len(set(map(str.casefold, headers))) == len(headers)
        and not any(": " in header or " | " in header for header in headers)
    )


def _wrapped_headers(first: list[str], second_row: list[CellLines]) -> list[str]:
    second = _header_labels(second_row)
    if (
        not second
        or second[0]
        or any(_NUMBER.fullmatch(value) for value in [*first, *second])
    ):
        return []
    # A wrapped header can repeat a prefix in separate columns, with the
    # remaining text detected as a row of its own.
    return [
        f"{prefix} {suffix}" if suffix else prefix
        for prefix, suffix in zip(first, second, strict=True)
    ]


def _subtable_body_rows(headers: list[str], row: list[CellLines]) -> list[list[str]]:
    rows = _row_cells(row)
    if rows:
        return rows

    # A single percentage aligned with the row's first line can anchor
    # wrapped prose in an adjacent answer or evidence column.
    positions = [cell[0][0] for cell in row if cell]
    if not positions or max(positions) - min(positions) > 3:
        return []
    for header, cell in zip(headers[1:], row[1:], strict=True):
        if len(cell) == 1 and (
            (header == "%" and _NUMBER.fullmatch(cell[0][1]))
            or (header.endswith(" %") and _PERCENT_WITH_LABEL.fullmatch(cell[0][1]))
        ):
            return [[" ".join(text for _, text in entries) for entries in row]]
    return []


def _subtable_rows(
    header: list[CellLines],
    grid: list[list[CellLines]],
    bounds: list[Box],
    caption: str,
) -> list[TableRow] | None:
    first = _header_labels(header)
    if not first or not first[0]:
        return None
    first_keys = [label.casefold() for label in first]
    boundaries = [(0, first)]
    for i, row in enumerate(grid, start=1):
        labels = _header_labels(row)
        if not labels:
            continue
        shared = sum(
            bool(label) and label.casefold() == key
            for label, key in zip(labels, first_keys, strict=True)
        )
        if (
            labels[0].casefold() == first_keys[0]
            and shared >= 2
            and not any(_NUMBER.fullmatch(label) for label in labels)
        ):
            boundaries.append((i, labels))
    if len(boundaries) == 1:
        return None

    evidence = []
    ends = [index - 1 for index, _ in boundaries[1:]] + [len(grid)]
    for number, ((start, labels), end) in enumerate(
        zip(boundaries, ends, strict=True), 1
    ):
        band = grid[start:end]
        occupied = [
            i for i, label in enumerate(labels) if label or any(row[i] for row in band)
        ]
        headers = [labels[i] for i in occupied]
        if not valid_table_headers(headers):
            continue
        for row, box in zip(band, bounds[start:end], strict=True):
            columns = [row[i] for i in occupied]
            body = _subtable_body_rows(headers, columns)
            for values, region in zip(
                body, _row_regions(box, columns, len(body)), strict=True
            ):
                fields: list[tuple[str, str]] = []
                # The grid may merge a category and its percent into one cell.
                # Split only a labeled value with an explicit trailing percent.
                for label, value in zip(headers, values, strict=True):
                    pair = (
                        _PERCENT_WITH_LABEL.fullmatch(value)
                        if label.endswith(" %")
                        else None
                    )
                    if pair:
                        fields.extend(
                            ((label.removesuffix(" %"), pair[1]), ("%", pair[2]))
                        )
                    else:
                        fields.append((label, value))
                keys = [key for key, _ in fields]
                if not valid_table_headers(keys):
                    continue
                text = format_table_row(keys, [cell for _, cell in fields])
                if text:
                    subtable = f"Subtable {number}\n{text}"
                    evidence.append(
                        TableRow(
                            f"{caption}\n{subtable}" if caption else subtable, region
                        )
                    )
    return evidence


def _numeric_rows(
    headers: tuple[str, ...],
    grid: list[list[CellLines]],
    bounds: list[Box],
    caption: str,
) -> list[TableRow]:
    evidence = []
    for row, box in zip(grid, bounds, strict=True):
        body = _row_cells(row)
        for cells, region in zip(body, _row_regions(box, row, len(body)), strict=True):
            text = format_table_row(headers, cells)
            if text:
                evidence.append(
                    TableRow(f"{caption}\n{text}" if caption else text, region)
                )
    return evidence


def _column_edges(
    boxes: list[Box | None], width: float
) -> tuple[tuple[float, float], ...]:
    if any(box is None for box in boxes):
        return ()
    return tuple((box[0] / width, box[2] / width) for box in boxes if box is not None)


def same_table_columns(
    edges: tuple[tuple[float, float], ...],
    previous: TableColumns,
    *,
    variable_outer_edges: bool = False,
) -> bool:
    new_edges = tuple(chain.from_iterable(edges))
    old_edges = tuple(chain.from_iterable(previous.edges))
    tolerance = 0.008
    if variable_outer_edges:
        # The outside edges of a borderless grid follow its longest labels or values.
        new_edges, old_edges = new_edges[1:-1], old_edges[1:-1]
        tolerance = 0.012
    return len(new_edges) == len(old_edges) and all(
        isclose(new, old, abs_tol=tolerance)
        for new, old in zip(new_edges, old_edges, strict=True)
    )


def same_table_headers(headers: Sequence[str], previous: TableColumns) -> bool:
    return tuple(map(str.casefold, headers)) == tuple(
        map(str.casefold, previous.headers)
    )


def _continued_rows(
    table: pymupdf.table.Table,
    words: list[Word],
    width: float,
    previous: TableColumns,
) -> list[TableRow]:
    rows = table.rows
    grid = [[_cell_lines(cell, words) for cell in row.cells] for row in rows]
    if not grid:
        return []
    occupied = [i for i in range(len(grid[0])) if any(row[i] for row in grid)]
    if not all(
        same_table_columns(
            _column_edges([row.cells[i] for i in occupied], width), previous
        )
        for row in rows
    ):
        return []
    grid = [[row[i] for i in occupied] for row in grid]
    first = _row_cells(grid[0])
    repeats_header = len(first) == 1 and same_table_headers(first[0], previous)
    if not repeats_header and (
        not first or not all(format_table_row(previous.headers, row) for row in first)
    ):
        return []
    if table.header.external:
        # A complete external header with different labels takes precedence.
        header = _header_labels(
            [_cell_lines(table.header.cells[i], words) for i in occupied]
        )
        if (
            header
            and valid_table_headers(header)
            and not same_table_headers(header, previous)
        ):
            return []
    start = int(repeats_header)
    return _numeric_rows(
        previous.headers,
        grid[start:],
        [row.bbox for row in rows[start:]],
        previous.caption,
    )


def extract_table_rows(
    page: pymupdf.Page, previous_tables: list[TableColumns]
) -> tuple[list[TableRow], list[TableColumns]]:
    """Read numeric tables using cell boundaries and the page's words."""
    try:
        tables = page.find_tables().tables
    except (RuntimeError, ValueError):
        # Table detection is optional for a page that still has readable text.
        return [], []
    if not tables:
        return [], []
    words = [
        Word((x0 + x1) / 2, (y0 + y1) / 2, y1 - y0, text)
        for x0, y0, x1, y1, text, *_ in page.get_text("words")
    ]

    evidence = []
    current_tables = []
    table_boxes = [table.bbox for table in tables]
    blocks = page.get_text("blocks")
    width = page.cropbox.width
    height = page.cropbox.height
    top_boundary = height * 0.25
    one_table_near_top = sum(box[1] <= top_boundary for box in table_boxes) == 1
    for table in tables:
        label = find_table_caption(blocks, table.bbox, table_boxes)
        caption = label.text if label else ""
        ends_near_bottom = table.bbox[3] >= height * 0.75
        previous = find_previous_table(
            label, previous_tables, one_table_near_top and table.bbox[1] <= top_boundary
        )
        if previous is not None:
            continued = _continued_rows(table, words, width, previous)
            if continued:
                evidence.extend(continued)
                current_tables.append(
                    replace(previous, ends_near_bottom=ends_near_bottom)
                )
                continue

        header_boxes = table.header.cells
        header_cells = [_cell_lines(cell, words) for cell in header_boxes]
        data_rows = table.rows if table.header.external else table.rows[1:]
        bounds = [row.bbox for row in data_rows]
        row_boxes = [row.cells for row in data_rows]
        grid = [[_cell_lines(cell, words) for cell in row] for row in row_boxes]
        if any(len(row) != len(header_cells) for row in grid):
            continue
        subtables = _subtable_rows(header_cells, grid, bounds, caption)
        if subtables is not None:
            evidence.extend(subtables)
            continue
        # The detected grid can include a thin, entirely empty separator column.
        occupied = [
            i
            for i, cell in enumerate(header_cells)
            if cell or any(row[i] for row in grid)
        ]
        header_cells = [header_cells[i] for i in occupied]
        if len(header_cells) < 2 or not grid:
            continue
        grid = [[row[i] for i in occupied] for row in grid]
        row_boxes = [[row[i] for i in occupied] for row in row_boxes]
        start = 0
        if all(len(cell) == 1 for cell in header_cells):
            headers = [cell[0][1] for cell in header_cells]
            if (
                label
                and label.continued
                and any(_NUMBER.fullmatch(value) for value in headers[1:])
            ):
                continue
            if not valid_table_headers(headers) and len(grid) > 1:
                headers = _wrapped_headers(headers, grid[0])
                start = 1
        else:
            grouped = _grouped_headers(
                [header_boxes[i] for i in occupied],
                row_boxes,
                grid,
                words,
            )
            if grouped is None:
                continue
            headers, start = grouped
        if not headers or not valid_table_headers(headers):
            continue
        edges = _column_edges(row_boxes[start], width)
        matching_headers = (
            previous
            if previous is not None
            and same_table_headers(headers, previous)
            and same_table_columns(edges, previous, variable_outer_edges=True)
            else None
        )
        key = None
        if matching_headers:
            caption = matching_headers.caption
            key = matching_headers.key
        elif label and not label.continued:
            key = label.key
        rows = _numeric_rows(tuple(headers), grid[start:], bounds[start:], caption)
        evidence.extend(rows)
        if key and edges and rows:
            current_tables.append(
                TableColumns(key, caption, tuple(headers), edges, ends_near_bottom)
            )
    unique = {}
    for row in evidence:
        unique.setdefault(row.text, row)
    return list(unique.values()), current_tables
