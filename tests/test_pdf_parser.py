from io import BytesIO
from math import atan2, cos, degrees, radians, sin
from pathlib import Path
from shutil import which

import pymupdf
import pytest
from PIL import Image, ImageFilter

from paper_rag.data import local_ocr
from paper_rag.data.pdf_parser import PaperPDFError, parse_paper_pdf
from paper_rag.data.sentence_token_chunker import chunk_paper_by_sentence


class WordCounter:
    def count(self, text: str) -> int:
        return len(text.split())


def test_preserves_pdf_pages_through_chunking(tmp_path: Path) -> None:
    path = tmp_path / "paper.pdf"
    with pymupdf.open() as document:
        document.set_metadata({"title": "Sample Paper"})
        document.new_page().insert_text(
            (72, 72), "The first page contains an abstract."
        )
        document.new_page()
        document.new_page().insert_text((72, 72), "The final page reports the result.")
        document.save(path)

    paper = parse_paper_pdf(path)
    chunks = chunk_paper_by_sentence(paper, token_counter=WordCounter(), max_tokens=512)

    assert paper.title == "Sample Paper"
    assert paper.split == "library"
    assert [section.section_index for section in paper.sections] == [0, 2]
    assert [chunk.section_index for chunk in chunks] == [0, 2]
    assert chunks[1].section_name == "Page 3"
    assert chunks[1].spans[0].paragraph_index == 0
    assert chunks[1].text == "The final page reports the result."


def test_reads_simple_two_column_page_in_column_order(tmp_path: Path) -> None:
    path = tmp_path / "columns.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=600)
        page.insert_text((72, 72), "Left column first.")
        page.insert_text((330, 76), "Right column first.")
        page.insert_text((72, 115), "Left column second.")
        page.insert_text((330, 119), "Right column second.")
        document.save(path)

    paragraphs = parse_paper_pdf(path).sections[0].paragraphs
    assert [paragraph.text for paragraph in paragraphs] == [
        "Left column first.",
        "Left column second.",
        "Right column first.",
        "Right column second.",
    ]


def test_table_rows_keep_column_labels_and_exact_values_through_chunking(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rows.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Abstract.")
        page = document.new_page()
        for y in (100, 125, 175, 200):
            page.draw_line((65, y), (390, y))
        for x in (65, 170, 285, 390):
            page.draw_line((x, 100), (x, 200))
        rows = [
            (118, ("Fold", "SUPPORTS", "All")),
            (143, ("Train", "332", "809")),
            (165, ("Dev", "124", "300")),
            (192, ("All", "556", "1,409")),
        ]
        for y, cells in rows:
            for x, value in zip((75, 180, 295), cells, strict=True):
                page.insert_text((x, y), value)
        page.insert_text((65, 224), "Table 2: Claim labels.")
        document.save(path)

    paper = parse_paper_pdf(path)
    chunks = chunk_paper_by_sentence(paper, token_counter=WordCounter(), max_tokens=20)
    table_rows = [chunk for chunk in chunks if chunk.kind == "table"]

    assert [row.section_index for row in table_rows] == [1, 1, 1]
    assert [row.text for row in table_rows] == [
        "Table 2: Claim labels.\nFold: Train | SUPPORTS: 332 | All: 809",
        "Table 2: Claim labels.\nFold: Dev | SUPPORTS: 124 | All: 300",
        "Table 2: Claim labels.\nFold: All | SUPPORTS: 556 | All: 1,409",
    ]
    regions = [row.model_dump().get("table_row_region") for row in table_rows]
    assert all(regions)
    assert regions[0]["bottom"] <= regions[1]["top"]
    assert regions[1]["bottom"] <= regions[2]["top"]
    for region, y in zip(regions, (143, 165, 192), strict=True):
        assert region["top"] * 842 < y < region["bottom"] * 842


@pytest.mark.parametrize("split_header", [False, True])
def test_table_rows_preserve_parent_headers_for_repeated_column_names(
    tmp_path: Path, split_header: bool
) -> None:
    path = tmp_path / "grouped-table.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        for y in (100, 150, 180, 210):
            page.draw_line((65, y), (510, y))
        if split_header:
            page.draw_line((170, 125), (510, 125))
        for x in (65, 170, 340, 510):
            page.draw_line((x, 100), (x, 210))
        for x in (255, 425):
            page.draw_line((x, 125 if split_header else 150), (x, 210))
        for x, y, label in (
            (75, 131, "Input"),
            (224, 117, "Extractive"),
            (395, 117, "Overall"),
            (193, 140, "Dev."),
            (278, 140, "Test"),
            (363, 140, "Dev."),
            (448, 140, "Test"),
        ):
            page.insert_text((x, y), label)
        for y, cells in (
            (170, ("Q only", "4.60", "5.91", "17.81", "22.48")),
            (200, ("Q+Full Text", "26.07", "30.96", "29.05", "32.80")),
        ):
            for x, text in zip((75, 193, 278, 363, 448), cells, strict=True):
                page.insert_text((x, y), text)
        page.insert_text((65, 230), "Table 2: Answer F1.")
        document.save(path)

    paper = parse_paper_pdf(path)
    rows = [p.text for p in paper.sections[0].paragraphs if p.kind == "table"]
    assert len(rows) == 2
    assert rows[1] == (
        "Table 2: Answer F1.\nInput: Q+Full Text | Extractive / Dev.: 26.07 | "
        "Extractive / Test: 30.96 | Overall / Dev.: 29.05 | Overall / Test: 32.80"
    )


def test_stacked_subtables_keep_their_own_headers_and_percentages(
    tmp_path: Path,
) -> None:
    path = tmp_path / "stacked.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        for y in (100, 125, 168, 193, 230):
            page.draw_line((65, y), (510, y))
        for x in (65, 210, 375, 510):
            page.draw_line((x, 100), (x, 230))
        for y, question, content, kind, rate in (
            (118, "Question", "Answer", "Type", "%"),
            (143, "First question", "A wrapped", "Shared", "24.2%"),
            (186, "Question", "Evidence", "Type", "%"),
            (212, "Second question", "A source passage", "Shared", "11.6%"),
        ):
            for x, text in zip(
                (75, 220, 385, 465), (question, content, kind, rate), strict=True
            ):
                page.insert_text((x, y), text)
        page.insert_text((220, 156), "answer")
        page.insert_text((65, 252), "Table 1: Examples.")
        document.save(path)

    (section,) = parse_paper_pdf(path).sections
    rows = [
        paragraph.text for paragraph in section.paragraphs if paragraph.kind == "table"
    ]
    assert rows == [
        "Table 1: Examples.\nSubtable 1\nQuestion: First question | Answer: A wrapped answer | Type: Shared | %: 24.2%",
        "Table 1: Examples.\nSubtable 2\nQuestion: Second question | Evidence: A source passage | Type: Shared | %: 11.6%",
    ]


def _draw_claim_table(
    page: pymupdf.Page,
    top: int,
    caption: str,
    rows: list[tuple[str, str, str]],
    *,
    edges: tuple[int, int, int, int] = (65, 170, 285, 390),
) -> None:
    bottom = top + 25 * len(rows)
    for x in edges:
        page.draw_line((x, top), (x, bottom))
    for y in range(top, bottom + 1, 25):
        page.draw_line((edges[0], y), (edges[-1], y))
    if caption:
        page.insert_text((edges[0], top - 16), caption)
    for index, cells in enumerate(rows):
        for x, value in zip(edges[:3], cells, strict=True):
            page.insert_text((x + 10, top + index * 25 + 17), value)


@pytest.mark.parametrize(
    "continuation",
    ["Table 2 (continued)", "Table 2. (continued)", "Continued from previous page"],
)
def test_continued_table_keeps_original_headers_and_physical_row_locations(
    tmp_path: Path,
    continuation: str,
) -> None:
    path = tmp_path / "continued.pdf"
    with pymupdf.open() as document:
        _draw_claim_table(
            document.new_page(),
            745,
            "Table 2: Claim labels.",
            [("Fold", "SUPPORTS", "All"), ("Train", "332", "809")],
        )
        _draw_claim_table(
            document.new_page(),
            110,
            continuation,
            [("Dev", "124", "300"), ("Validation", "100", "200")],
        )
        _draw_claim_table(
            document.new_page(),
            110,
            "Table 2 (continued): Claim labels.",
            [("Fold", "SUPPORTS", "All"), ("Test", "65", "198")],
        )
        document.save(path)

    paper = parse_paper_pdf(path)
    chunks = chunk_paper_by_sentence(paper, token_counter=WordCounter(), max_tokens=20)
    rows = [chunk for chunk in chunks if chunk.kind == "table"]
    assert [row.section_index for row in rows] == [0, 1, 1, 2]
    assert [row.text for row in rows] == [
        "Table 2: Claim labels.\nFold: Train | SUPPORTS: 332 | All: 809",
        "Table 2: Claim labels.\nFold: Dev | SUPPORTS: 124 | All: 300",
        "Table 2: Claim labels.\nFold: Validation | SUPPORTS: 100 | All: 200",
        "Table 2: Claim labels.\nFold: Test | SUPPORTS: 65 | All: 198",
    ]
    with pymupdf.open(path) as document:
        for row, label, value in zip(
            rows,
            ("Train", "Dev", "Validation", "Test"),
            ("332", "124", "100", "65"),
            strict=True,
        ):
            page = document[row.section_index]
            region = row.table_row_region
            assert region is not None
            box = pymupdf.Rect(
                region.left * page.rect.width,
                region.top * page.rect.height,
                region.right * page.rect.width,
                region.bottom * page.rect.height,
            )
            assert page.get_textbox(box).split()[:2] == [label, value]


@pytest.mark.parametrize(
    ("caption", "blank_page", "edges", "has_header"),
    [
        ("Table 3: Other results.", False, (65, 170, 285, 390), True),
        ("", False, (65, 170, 285, 390), True),
        ("Table 2 (continued)", False, (65, 170, 285, 390), True),
        ("Table 2 (continued)", True, (65, 170, 285, 390), False),
        ("Table 2 (continued)", False, (65, 215, 285, 390), False),
        ("Table 3 (continued)", False, (65, 170, 285, 390), False),
    ],
)
def test_does_not_inherit_headers_without_matching_adjacent_table(
    tmp_path: Path,
    caption: str,
    blank_page: bool,
    edges: tuple[int, int, int, int],
    has_header: bool,
) -> None:
    path = tmp_path / "separate-tables.pdf"
    with pymupdf.open() as document:
        _draw_claim_table(
            document.new_page(),
            745,
            "Table 2: Claim labels.",
            [("Fold", "SUPPORTS", "All"), ("Train", "332", "809")],
        )
        if blank_page:
            document.new_page()
        first = (
            ("Partition", "REFUTES", "Total") if has_header else ("Eval", "100", "200")
        )
        _draw_claim_table(
            document.new_page(),
            110,
            caption,
            [first, ("Dev", "124", "300")],
            edges=edges,
        )
        document.save(path)

    rows = [
        paragraph.text
        for paragraph in parse_paper_pdf(path).sections[-1].paragraphs
        if paragraph.kind == "table"
    ]
    assert [row.splitlines()[-1] for row in rows] == (
        ["Partition: Dev | REFUTES: 124 | Total: 300"] if has_header else []
    )
    assert all("Table 2: Claim labels." not in row for row in rows)


def test_continuation_does_not_index_repeated_year_headers_as_data(
    tmp_path: Path,
) -> None:
    path = tmp_path / "annual-counts.pdf"
    with pymupdf.open() as document:
        for caption, data in (
            ("Table 2: Yearly totals.", ("North", "48", "51")),
            ("Table 2 (continued)", ("South", "71", "86")),
        ):
            _draw_claim_table(
                document.new_page(), 110, caption, [("Region", "2023", "2024"), data]
            )
        document.save(path)

    rows = [
        paragraph.text
        for paragraph in parse_paper_pdf(path).sections[-1].paragraphs
        if paragraph.kind == "table"
    ]
    assert rows == ["Table 2: Yearly totals.\nRegion: South | 2023: 71 | 2024: 86"]


@pytest.mark.parametrize(("first_top", "second_top"), [(210, 110), (745, 310)])
def test_continuation_without_table_number_requires_page_boundary(
    tmp_path: Path, first_top: int, second_top: int
) -> None:
    path = tmp_path / "unlinked-continuation.pdf"
    with pymupdf.open() as document:
        _draw_claim_table(
            document.new_page(),
            first_top,
            "Table 2: Claim labels.",
            [("Fold", "SUPPORTS", "All"), ("Train", "332", "809")],
        )
        _draw_claim_table(
            document.new_page(),
            second_top,
            "Continued from previous page",
            [("Dev", "124", "300"), ("Test", "65", "198")],
        )
        document.save(path)

    section = parse_paper_pdf(path).sections[-1]
    assert all(paragraph.kind == "text" for paragraph in section.paragraphs)
    assert any("Dev" in paragraph.text for paragraph in section.paragraphs)


def test_continuation_without_table_number_rejects_two_possible_previous_tables(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ambiguous-continuation.pdf"
    with pymupdf.open() as document:
        first_page = document.new_page()
        _draw_claim_table(
            first_page,
            655,
            "Table 1: Counts.",
            [("Fold", "SUPPORTS", "All"), ("Train", "332", "809")],
        )
        _draw_claim_table(
            first_page,
            750,
            "Table 2: Other counts.",
            [("Fold", "REFUTES", "Total"), ("Train", "38", "809")],
        )
        _draw_claim_table(
            document.new_page(),
            110,
            "Continued from previous page",
            [("Dev", "124", "300"), ("Test", "65", "198")],
        )
        document.save(path)

    sections = parse_paper_pdf(path).sections
    assert len([p for p in sections[0].paragraphs if p.kind == "table"]) == 2
    assert all(p.kind == "text" for p in sections[1].paragraphs)


def test_appendix_continuation_joins_wrapped_labels_before_citing_data(
    tmp_path: Path,
) -> None:
    path = tmp_path / "appendix.pdf"
    with pymupdf.open() as document:
        for caption, data, edges in (
            (
                "Appendix Table 2: Survey measures.",
                ("North", "5.22", "8.36"),
                (65, 170, 285, 390),
            ),
            (
                "Appendix Table 2 continued: Survey measures.",
                ("South", "7.19", "2.89"),
                (52, 175, 285, 390),
            ),
        ):
            _draw_claim_table(
                document.new_page(),
                110,
                caption,
                [
                    ("Region", "Mean for", "Mean for"),
                    ("", "First group", "Second group"),
                    data,
                ],
                edges=edges,
            )
        document.save(path)

    rows = [
        paragraph.text
        for section in parse_paper_pdf(path).sections
        for paragraph in section.paragraphs
        if paragraph.kind == "table"
    ]
    assert rows == [
        "Appendix Table 2: Survey measures.\nRegion: North | Mean for First group: 5.22 | Mean for Second group: 8.36",
        "Appendix Table 2: Survey measures.\nRegion: South | Mean for First group: 7.19 | Mean for Second group: 2.89",
    ]


def test_uses_filename_fallback_and_content_based_id(tmp_path: Path) -> None:
    path = tmp_path / "original.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "An example sentence.")
        document.save(path)
    renamed = tmp_path / "renamed.pdf"
    renamed.write_bytes(path.read_bytes())

    original = parse_paper_pdf(path)
    copy = parse_paper_pdf(renamed)

    assert original.title == "original"
    assert copy.title == "renamed"
    assert original.paper_id == copy.paper_id


def test_rejects_pdf_without_extractable_text(tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(path)

    with pytest.raises(PaperPDFError, match="no extractable text"):
        parse_paper_pdf(path)


@pytest.mark.skipif(which("tesseract") is None, reason="requires local Tesseract")
@pytest.mark.parametrize("rules", ["grid", "horizontal", "none"])
def test_reads_numbers_inside_table_cells_with_real_ocr(
    tmp_path: Path, monkeypatch, rules: str
) -> None:
    monkeypatch.setenv("PAPERPILOT_OCR_LANGUAGES", "eng")
    path = tmp_path / "claim-labels-scan.pdf"
    with pymupdf.open() as vector:
        page = vector.new_page(width=460, height=300)
        page.insert_text((40, 38), "Table 2: Claim labels", fontsize=16)
        if rules != "none":
            for y in (68, 112, 156, 200):
                page.draw_line((40, y), (420, y))
        if rules == "grid":
            for x in (40, 170, 300, 420):
                page.draw_line((x, 68), (x, 200))
        for y, row in zip(
            (95, 139, 183),
            (
                ("Fold", "REFUTES", "Total"),
                ("Dev", "124", "300"),
                ("Test", "65", "198"),
            ),
            strict=True,
        ):
            for x, value in zip((52, 182, 312), row, strict=True):
                page.insert_text((x, y), value, fontsize=16)
        pixels = page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
    with pymupdf.open() as scan:
        page = scan.new_page(width=460, height=300)
        page.insert_image(page.rect, stream=pixels)
        scan.save(path)

    (section,) = parse_paper_pdf(path).sections
    assert section.ocr
    assert [p.text for p in section.paragraphs if p.kind == "table"] == [
        "Table 2: Claim labels\nFold: Dev | REFUTES: 124 | Total: 300",
        "Table 2: Claim labels\nFold: Test | REFUTES: 65 | Total: 198",
    ]


@pytest.mark.parametrize(
    ("caption", "shift", "gap", "linked"),
    [
        ("Table 2 (continued)", 0, False, True),
        ("Continued from previous page", 0, False, True),
        ("Table 3 (continued)", 0, False, False),
        ("More results", 0, False, False),
        ("Table 2 (continued)", 45, False, False),
        ("Table 2 (continued)", 0, True, False),
    ],
)
def test_headerless_ocr_continuation_requires_a_marker_and_matching_columns(
    tmp_path: Path, monkeypatch, caption: str, shift: int, gap: bool, linked: bool
) -> None:
    width, height = 400, 400

    def words(lines):
        return [
            local_ocr._Word(
                value, (x, y, x + 6 * len(value), y + 12), (str(y), "1", "1"), 95
            )
            for y, cells in lines
            for x, value in cells
        ]

    first = words(
        [
            (270, [(24, "Table 2: Claim labels")]),
            (294, [(24, "Fold"), (140, "REFUTES"), (240, "Total")]),
            (320, [(24, "Dev"), (140, "124"), (240, "300")]),
            (346, [(24, "Test"), (140, "198"), (240, "520")]),
        ]
    )
    second = words(
        [
            (18, [(24, caption)]),
            (44, [(24, "East"), (140 + shift, "142"), (240, "609")]),
            (70, [(24, "West"), (140 + shift, "213"), (240, "814")]),
        ]
    )
    # The raster is blank because this test supplies the OCR engine's words.
    raster = BytesIO()
    Image.new("L", (width, height), 255).save(raster, format="PNG")
    scans = iter((first, second))

    def recognize(_png, *, sparse):
        if sparse:
            return second
        return next(scans)

    monkeypatch.setattr(local_ocr, "_recognize", recognize)
    path = tmp_path / "continued-scan.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=width / 4, height=height / 4)
        page.insert_image(page.rect, stream=raster.getvalue())
        if gap:
            document.new_page()
        page = document.new_page(width=width / 4, height=height / 4)
        page.insert_image(page.rect, stream=raster.getvalue())
        document.save(path)

    source, continuation = parse_paper_pdf(path).sections
    assert source.ocr and continuation.ocr
    assert continuation.section_index == 1 + int(gap)
    rows = [p for p in continuation.paragraphs if p.kind == "table"]
    if linked:
        assert [row.text for row in rows] == [
            "Table 2: Claim labels\nFold: East | REFUTES: 142 | Total: 609",
            "Table 2: Claim labels\nFold: West | REFUTES: 213 | Total: 814",
        ]
        region = rows[0].table_row_region
        assert (
            region is not None
            and region.top <= 44 / height < region.bottom < 70 / height
        )
    else:
        assert not rows
        assert any("142" in p.text for p in continuation.paragraphs)


@pytest.mark.skipif(which("tesseract") is None, reason="requires local Tesseract")
@pytest.mark.parametrize("tilt", [-4.5, 4.5])
def test_ocr_reads_a_faint_skewed_scan_and_locates_the_line_on_the_source(
    tmp_path: Path, monkeypatch, tilt: float
) -> None:
    monkeypatch.setenv("PAPERPILOT_OCR_LANGUAGES", "eng")
    path = tmp_path / "skewed-scan.pdf"
    width, height = 460, 300
    with pymupdf.open() as document:
        page = document.new_page(width=width, height=height)
        page.insert_text((40, 38), "Table 2: Claim labels", fontsize=16)
        for y in (68, 112, 156, 200):
            page.draw_line((40, y), (420, y), width=1.2)
        for x in (40, 170, 300, 420):
            page.draw_line((x, 68), (x, 200), width=1.2)
        for y, row in zip(
            (95, 139, 183),
            (
                ("Fold", "REFUTES", "Total"),
                ("Dev", "124", "300"),
                ("Test", "65", "198"),
            ),
            strict=True,
        ):
            for x, value in zip((52, 182, 312), row, strict=True):
                page.insert_text((x, y), value, fontsize=16)
        raster = page.get_pixmap(colorspace=pymupdf.csGRAY)
    original = Image.frombytes("L", (width, height), raster.samples)
    faint = original.filter(ImageFilter.GaussianBlur(0.6)).point(
        lambda value: 145 + value * 90 / 255
    )
    skewed = faint.rotate(tilt, resample=Image.Resampling.BICUBIC, fillcolor=235)
    png = BytesIO()
    skewed.save(png, format="PNG")
    with pymupdf.open() as scan:
        page = scan.new_page(width=width, height=height)
        page.insert_image(page.rect, stream=png.getvalue())
        scan.save(path)

    (section,) = parse_paper_pdf(path).sections
    dev = next(
        p for p in section.paragraphs if p.kind == "table" and "Fold: Dev" in p.text
    )
    assert dev.text.splitlines()[-1] == "Fold: Dev | REFUTES: 124 | Total: 300"
    region = dev.table_row_region
    assert region is not None and region.quad is not None
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = region.quad
    assert degrees(atan2((y1 - y0) * height, (x1 - x0) * width)) == pytest.approx(
        -tilt, abs=0.5
    )
    angle = radians(tilt)
    number_x = (
        width / 2 + cos(angle) * (192 - width / 2) + sin(angle) * (132 - height / 2)
    )
    number_y = (
        height / 2 - sin(angle) * (192 - width / 2) + cos(angle) * (132 - height / 2)
    )
    x = number_x / width
    upper = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    lower = y3 + (y2 - y3) * (x - x3) / (x2 - x3)
    assert upper < number_y / height < lower < (number_y + 44 * cos(angle)) / height


def test_contrast_enhancement_keeps_only_matching_numbers_in_the_same_position() -> (
    None
):
    def word(text, x, y):
        return local_ocr._Word(text, (x, y, x + 20, y + 12), ("1", "1", "1"), 92)

    enhanced = [
        word("Dev", 5, 15),
        word("124", 40, 15),
        word("32.80", 100, 15),
        word("198", 140, 15),
    ]
    original = [word("124", 42, 15), word("32.08", 100, 15), word("198", 140, 45)]

    checked = local_ocr._require_numeric_agreement(enhanced, original)

    assert [w.text for w in checked if w.confidence >= 75] == ["Dev", "124"]


@pytest.mark.parametrize("damaged_value", ["7,97", "7.97"])
def test_an_uncertain_ocr_cell_does_not_break_the_geometry_of_other_rows(
    monkeypatch, damaged_value: str
) -> None:
    words = []
    for y, values in (
        (24, ("Fold", "REFUTES", "Total")),
        (49, ("Train", "332", "809")),
        (74, ("Blurred", damaged_value, "300")),
        (99, ("Test", "65", "198")),
    ):
        for x, value in zip((35, 110, 190), values, strict=True):
            confidence = 0 if y == 74 and x == 110 else 95
            # The poorly segmented label also overlaps the following row's box.
            half_height = 22 if y == 74 and x == 35 else 5
            words.append(
                local_ocr._Word(
                    value,
                    (x, y - half_height, x + 23, y + half_height),
                    (str(y), "1", "1"),
                    confidence,
                )
            )
    monkeypatch.setattr(local_ocr, "_recognize", lambda *args, **kwargs: words)
    with pymupdf.open() as document:
        page = document.new_page(width=65, height=29)
        paragraphs = local_ocr.recognize_raster_page(page)

    assert [p.text for p in paragraphs if p.kind == "table"] == [
        "Fold: Train | REFUTES: 332 | Total: 809",
        "Fold: Test | REFUTES: 65 | Total: 198",
    ]


@pytest.mark.parametrize(
    "positions",
    [
        ((0, 0), (310, 0)),
        ((0, 0), (310, 14)),
        ((0, 0), (0, 130)),
        ((0, 0), (310, 0), (620, 0)),
    ],
)
@pytest.mark.parametrize("hide_second_header", [False, True])
def test_screenshot_tables_keep_their_own_headers_captions_and_rows(
    monkeypatch, positions, hide_second_header: bool
):
    words = []
    for number, (dx, dy) in enumerate(positions, start=1):
        for y, line in (
            (24, ((24, "Table"), (64, f"{number}:"), (84, f"Report-{number}"))),
            (48, ((24, "Fold"), (110, f"Count-{number}"), (204, "Total"))),
            (72, ((24, "Train"), (110, str(31 * number)), (204, "400"))),
            (96, ((24, "Dev"), (110, str(12 * number)), (204, "100"))),
        ):
            if hide_second_header and number == 2 and y == 48:
                continue
            for x, value in line:
                left, top = x + dx, y + dy
                words.append(
                    local_ocr._Word(
                        value,
                        (left, top, left + max(12, 6 * len(value)), top + 12),
                        (str(top), "1", "1"),
                        95,
                    )
                )
    monkeypatch.setattr(local_ocr, "_recognize", lambda *args, **kwargs: words)
    with pymupdf.open() as document:
        page = document.new_page(width=230, height=66)
        paragraphs = local_ocr.recognize_raster_page(page)

    rows = [p for p in paragraphs if p.kind == "table"]
    if hide_second_header:
        assert len(rows) == 2 * (len(positions) - 1)
        assert all(
            p.text.startswith(("Table 1: Report-1\n", "Table 3: Report-3\n"))
            for p in rows
        )
        assert not any(
            "Train 31 400 Train" in p.text or "Fold Count-1 Total" in p.text
            for p in rows
        )
        assert any(p.kind == "text" and "24" in p.text for p in paragraphs)
        return
    assert len(rows) == 2 * len(positions)
    for number, (x, y) in enumerate(positions, start=1):
        current = [
            p for p in rows if p.text.startswith(f"Table {number}: Report-{number}\n")
        ]
        assert [p.text.splitlines()[-1] for p in current] == [
            f"Fold: Train | Count-{number}: {31 * number} | Total: 400",
            f"Fold: Dev | Count-{number}: {12 * number} | Total: 100",
        ]
        region = current[-1].table_row_region
        assert region is not None
        assert (
            x <= region.left * 920 < x + 35 and x + 215 < region.right * 920 < x + 260
        )
        assert y + 85 < region.top * 264 < y + 100 < region.bottom * 264 < y + 125


def test_separate_ocr_pass_recovers_a_small_neighboring_table(monkeypatch) -> None:
    def panel(dx, number, weak_header=False):
        words = []
        for y, entries in (
            (24, ((24, "Table"), (63, f"{number}:"), (85, f"Report-{number}"))),
            (48, ((24, "Fold"), (110, "Found"), (200, "Total"))),
            (72, ((24, "Train"), (110, str(17 * number)), (200, "400"))),
            (96, ((24, "Dev"), (110, str(29 * number)), (200, "100"))),
        ):
            for x, value in entries:
                confidence = 70 if value == "Found" and weak_header else 95
                word = local_ocr._Word(
                    value,
                    (dx + x, y, dx + x + 30, y + 12),
                    (str(y), "1", "1"),
                    confidence,
                )
                words.append(word)
        return words

    left, right = panel(0, 1), panel(330, 2, weak_header=True)
    gutter = (230 + 354) // 2

    def recognize(png, *, sparse):
        with Image.open(BytesIO(png)) as image:
            if image.width == 700:
                return [*left, *right]
            sx, sy = image.width / (700 - gutter), image.height / 216
        return [
            local_ocr._Word(
                word.text,
                (
                    round((word.box[0] - gutter) * sx),
                    round(word.box[1] * sy),
                    round((word.box[2] - gutter) * sx),
                    round(word.box[3] * sy),
                ),
                word.line,
                95,
            )
            for word in right
        ]

    monkeypatch.setattr(local_ocr, "_recognize", recognize)
    with pymupdf.open() as document:
        paragraphs = local_ocr.recognize_raster_page(
            document.new_page(width=175, height=54)
        )

    rows = [p for p in paragraphs if p.kind == "table"]
    recovered = next(
        p for p in rows if p.text.endswith("Fold: Dev | Found: 58 | Total: 100")
    )
    assert recovered.text.startswith("Table 2: Report-2\n")
    assert (
        recovered.table_row_region is not None
        and recovered.table_row_region.left > 0.45
    )


@pytest.mark.skipif(which("tesseract") is None, reason="requires local Tesseract")
@pytest.mark.parametrize("parents_present", [True, False])
def test_ocr_grouped_table_uses_only_columns_with_unambiguous_parent_names(
    tmp_path: Path, monkeypatch, parents_present: bool
) -> None:
    monkeypatch.setenv("PAPERPILOT_OCR_LANGUAGES", "eng")
    path = tmp_path / "metrics-scan.pdf"
    body = (
        ("Brief", "4.60", "5.91", "17.81", "22.48"),
        ("Abstract", "6.69", "7.97", "18.60", "22.30"),
        ("Full text", "26.07", "30.96", "29.05", "32.80"),
    )
    with pymupdf.open() as vector:
        page = vector.new_page(width=600, height=300)
        page.insert_text((40, 36), "Table 2: Answer F1", fontsize=16)
        if parents_present:
            for center, name in [(270, "Extractive"), (462, "Overall")]:
                width = pymupdf.get_text_length(name, fontsize=16)
                page.insert_text((center - width / 2, 78), name, fontsize=16)
        page.insert_text((40, 93), "Input", fontsize=16)
        for center, name in zip(
            (228, 312, 420, 504), ("Dev", "Test", "Dev", "Test"), strict=True
        ):
            width = pymupdf.get_text_length(name, fontsize=16)
            page.insert_text((center - width / 2, 104), name, fontsize=16)
        for y, (label, *values) in zip((142, 178, 214), body, strict=True):
            page.insert_text((40, y), label, fontsize=16)
            for center, value in zip((228, 312, 420, 504), values, strict=True):
                width = pymupdf.get_text_length(value, fontsize=16)
                page.insert_text((center - width / 2, y), value, fontsize=16)
        pixels = page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
    with pymupdf.open() as scan:
        page = scan.new_page(width=600, height=300)
        page.insert_image(page.rect, stream=pixels)
        scan.save(path)

    (section,) = parse_paper_pdf(path).sections
    rows = [p for p in section.paragraphs if p.kind == "table"]
    assert section.ocr
    if parents_present:
        assert [row.text for row in rows] == [
            f"Table 2: Answer F1\nInput: {label} | Extractive / Dev: {ed} | "
            f"Extractive / Test: {et} | Overall / Dev: {od} | Overall / Test: {ot}"
            for label, ed, et, od, ot in body
        ]
        region = rows[-1].table_row_region
        assert region is not None
        assert 178 < region.top * 300 < 214 < region.bottom * 300 < 235
    else:
        assert not rows
        assert any("32.80" in paragraph.text for paragraph in section.paragraphs)


@pytest.mark.parametrize("parent_confidence", [95, 40])
@pytest.mark.parametrize("rules", [False, True])
def test_ocr_does_not_drop_an_uncertain_parent_from_an_aligned_header(
    monkeypatch, parent_confidence: int, rules: bool
) -> None:
    axes = (120, 190, 270, 340)
    lines = [
        (30, [(155, "Extractive", parent_confidence), (305, "Overall", 95)]),
        (
            47,
            list(
                zip(
                    (45, *axes),
                    ("Input", "Dev", "Test", "Precision", "Recall"),
                    [95] * 5,
                    strict=True,
                )
            ),
        ),
        (
            70,
            list(
                zip(
                    (45, *axes),
                    ("Brief", "4.60", "5.91", "17.81", "22.48"),
                    [95] * 5,
                    strict=True,
                )
            ),
        ),
        (
            93,
            list(
                zip(
                    (45, *axes),
                    ("Abstract", "6.69", "7.97", "18.60", "22.30"),
                    [95] * 5,
                    strict=True,
                )
            ),
        ),
    ]
    words = [
        local_ocr._Word(
            text, (x - 14, y - 5, x + 14, y + 5), (str(y), "1", "1"), confidence
        )
        for y, line in lines
        for x, text, confidence in line
    ]
    monkeypatch.setattr(local_ocr, "_recognize", lambda *args, **kwargs: words)
    with pymupdf.open() as document:
        page = document.new_page(width=110, height=55)
        if rules:
            for y in (5, 9.5, 15, 20.25, 26):
                page.draw_line((5, y), (93, y))
            for x in (5, 20, 38, 57, 76, 93):
                page.draw_line((x, 5), (x, 26))
        paragraphs = local_ocr.recognize_raster_page(page)

    rows = [p.text for p in paragraphs if p.kind == "table"]
    if parent_confidence == 95:
        assert rows == [
            (
                "Input: Brief | Extractive / Dev: 4.60 | Extractive / Test: 5.91 | "
                "Overall / Precision: 17.81 | Overall / Recall: 22.48"
            ),
            (
                "Input: Abstract | Extractive / Dev: 6.69 | Extractive / Test: 7.97 | "
                "Overall / Precision: 18.60 | Overall / Recall: 22.30"
            ),
        ]
    else:
        assert not rows
        assert any("22.48" in p.text for p in paragraphs)


@pytest.mark.parametrize("contents", [b"", b"not a PDF"])
def test_rejects_unreadable_pdf(tmp_path: Path, contents: bytes) -> None:
    path = tmp_path / "invalid.pdf"
    path.write_bytes(contents)

    with pytest.raises(PaperPDFError, match="Cannot open PDF"):
        parse_paper_pdf(path)
