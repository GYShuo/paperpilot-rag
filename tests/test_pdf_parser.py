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
