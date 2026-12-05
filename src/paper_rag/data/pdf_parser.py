from dataclasses import dataclass
from hashlib import sha256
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
class _TextBlock:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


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

        metadata = document.metadata or {}
        title = clean_text(metadata.get("title")) or title_fallback or path.stem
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
        title=title,
        abstract="",
        split="library",
        sections=sections,
    )
