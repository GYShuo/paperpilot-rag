import re
from dataclasses import dataclass

import pymupdf

from paper_rag.data.normalizer import clean_text

_CAPTION = re.compile(r"^Table\s+(?:\d+[a-z]?|[ivxlcdm]+)\s*[:.]", re.IGNORECASE)
_NUMBER = re.compile(
    r"[+\-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+\-−]?\d+|%)?"
)
Box = tuple[float, float, float, float]
CellLines = list[tuple[float, str]]


@dataclass(frozen=True)
class Word:
    x: float
    y: float
    height: float
    text: str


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


def _table_caption(page: pymupdf.Page, bbox: Box) -> str:
    candidates = []
    for x0, y0, x1, y1, raw, _, kind in page.get_text("blocks"):
        text = clean_text(raw.replace("\n", " "))
        if kind != 0 or not _CAPTION.match(text):
            continue
        overlap = min(bbox[2], x1) - max(bbox[0], x0)
        vertical_gap = max(y0 - bbox[3], bbox[1] - y1, 0.0)
        if overlap >= min(bbox[2] - bbox[0], x1 - x0) / 2 and vertical_gap <= 150:
            candidates.append((vertical_gap, text))
    return min(candidates)[1] if candidates else ""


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


def extract_table_rows(page: pymupdf.Page) -> list[str]:
    """Read numeric tables using cell boundaries and the page's words."""
    try:
        tables = page.find_tables().tables
    except (RuntimeError, ValueError):
        # Table detection is optional for a page that still has readable text.
        return []
    if not tables:
        return []
    words = [
        Word((x0 + x1) / 2, (y0 + y1) / 2, y1 - y0, text)
        for x0, y0, x1, y1, text, *_ in page.get_text("words")
    ]

    evidence = []
    for table in tables:
        header_boxes = table.header.cells
        header_cells = [_cell_lines(cell, words) for cell in header_boxes]
        data_rows = table.rows if table.header.external else table.rows[1:]
        row_boxes = [row.cells for row in data_rows]
        grid = [[_cell_lines(cell, words) for cell in row] for row in row_boxes]
        if any(len(row) != len(header_cells) for row in grid):
            continue
        # The detected grid can include a thin, entirely empty separator column.
        occupied = [
            i
            for i, cell in enumerate(header_cells)
            if cell or any(row[i] for row in grid)
        ]
        header_cells = [header_cells[i] for i in occupied]
        if len(header_cells) < 2:
            continue
        grid = [[row[i] for i in occupied] for row in grid]
        if all(len(cell) == 1 for cell in header_cells):
            headers = [cell[0][1] for cell in header_cells]
        else:
            grouped = _grouped_headers(
                [header_boxes[i] for i in occupied],
                [[row[i] for i in occupied] for row in row_boxes],
                grid,
                words,
            )
            if grouped is None:
                continue
            headers, start = grouped
            grid = grid[start:]
        if not all(headers) or len({header.casefold() for header in headers}) != len(
            headers
        ):
            continue
        if any(": " in header or " | " in header for header in headers):
            continue
        caption = _table_caption(page, table.bbox)
        for row in grid:
            for cells in _row_cells(row):
                if not cells[0] or not any(
                    _NUMBER.fullmatch(value) for value in cells[1:]
                ):
                    continue
                if any(" | " in cell for cell in cells):
                    continue
                fields = (
                    f"{header}: {value}"
                    for header, value in zip(headers, cells, strict=True)
                    if value
                )
                text = " | ".join(fields)
                evidence.append(f"{caption}\n{text}" if caption else text)
    return list(dict.fromkeys(evidence))
