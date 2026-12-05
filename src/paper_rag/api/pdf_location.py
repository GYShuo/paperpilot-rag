from base64 import b64encode
from functools import cache
from html import escape
from pathlib import Path
from string import Template

import pymupdf

from paper_rag.schemas import PageRegion


@cache
def _template() -> Template:
    path = Path(__file__).resolve().parents[1] / "web" / "pdf-location.html"
    return Template(path.read_text(encoding="utf-8"))


def parse_page_region(value: str) -> PageRegion:
    keys = ("left", "top", "right", "bottom")
    coordinates = value.split(",")
    if len(coordinates) != len(keys):
        raise ValueError("Expected four page coordinates.")
    return PageRegion.model_validate(dict(zip(keys, coordinates, strict=True)))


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
    )
