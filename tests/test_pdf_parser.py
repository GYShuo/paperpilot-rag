from pathlib import Path

import pymupdf
import pytest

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


@pytest.mark.parametrize("contents", [b"", b"not a PDF"])
def test_rejects_unreadable_pdf(tmp_path: Path, contents: bytes) -> None:
    path = tmp_path / "invalid.pdf"
    path.write_bytes(contents)

    with pytest.raises(PaperPDFError, match="Cannot open PDF"):
        parse_paper_pdf(path)
