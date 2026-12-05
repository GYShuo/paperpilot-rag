from io import BytesIO
from pathlib import Path
from shutil import which

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from paper_rag.data import local_ocr
from paper_rag.data.ocr_preprocessing import prepare_raster
from paper_rag.data.pdf_parser import parse_paper_pdf

_PHOTO_SIZE = (580, 450)
_SHEET_SIZE = (460, 300)
_VIEWS = (
    ((1.05, 0.32, 54), (0.16, 1.03, 56), (0.00062, 0.00011, 1)),
    ((1.04, 0.18, 70), (0.18, 1.08, 38), (0, 0.00081, 1)),
)


def _photograph(sheet, view, scale=1):
    inverse = (
        np.diag([scale, scale, 1])
        @ np.linalg.inv(view)
        @ np.diag([1 / scale, 1 / scale, 1])
    )
    coefficients = (inverse / inverse[2, 2]).flatten()[:8]
    return sheet.transform(
        tuple(edge * scale for edge in _PHOTO_SIZE),
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=Image.Resampling.BICUBIC,
        fillcolor=58,
    )


def _photo_point(view, x, y):
    u, v, scale = np.asarray(view) @ (x, y, 1)
    return u / scale / _PHOTO_SIZE[0], v / scale / _PHOTO_SIZE[1]


@pytest.mark.parametrize("view", _VIEWS)
def test_rectifies_a_full_sheet_and_maps_the_corners_back_to_the_photo(view) -> None:
    sheet = Image.new("L", _SHEET_SIZE, 239)
    draw = ImageDraw.Draw(sheet)
    draw.line((42, 140, 418, 140), fill=18, width=4)
    photo = _photograph(sheet, view)

    raster = prepare_raster(photo)

    width, height = raster.image.size
    dark_counts = (np.asarray(raster.image)[:, width // 4 : width * 3 // 4] < 100).sum(
        axis=1
    )
    assert dark_counts.max() >= width * 0.48
    assert np.argmax(dark_counts) / height == pytest.approx(
        140 / _SHEET_SIZE[1], abs=0.018
    )
    region = raster.row_region(0, 0, width, height)
    assert region is not None and region.quad is not None
    for corner, source in zip(
        region.quad, ((0, 0), (460, 0), (460, 300), (0, 300)), strict=True
    ):
        assert corner == pytest.approx(_photo_point(view, *source), abs=0.012)


def test_leaves_a_cropped_sheet_and_a_front_on_photo_on_the_existing_ocr_path() -> None:
    sheet = Image.new("L", _SHEET_SIZE, 239)
    cropped = _photograph(sheet, _VIEWS[0]).crop((70, 70, 540, 426))
    front_on = Image.new("L", _PHOTO_SIZE, 58)
    front_on.paste(sheet, (54, 50))

    for photo in (cropped, front_on):
        raster = prepare_raster(photo)
        assert raster.image.size == photo.size
        region = raster.row_region(20, 25, 110, 90)
        assert region is not None and region.quad is None


def test_recovers_sheet_proportions_from_a_pinhole_camera_view() -> None:
    # Projection of a flat rectangle with camera pitch, yaw and roll.
    view = (
        (0.542912, -0.265275, 158.130276),
        (-0.029233, 0.653343, 97.418678),
        (-0.000506327, -0.000299293, 1),
    )
    sheet = Image.new("L", _SHEET_SIZE, 240)
    photo = _photograph(sheet, view)

    width, height = prepare_raster(photo).image.size

    assert width / height == pytest.approx(sheet.width / sheet.height, rel=0.03)


def test_rectifies_a_sheet_when_a_lighter_patch_reaches_the_photo_edge() -> None:
    view = _VIEWS[0]
    photo = _photograph(Image.new("L", _SHEET_SIZE, 239), view)
    ImageDraw.Draw(photo).rectangle((0, 10, 28, 160), fill=165)

    raster = prepare_raster(photo)

    region = raster.row_region(0, 0, *raster.image.size)
    assert raster.perspective_corrected and region and region.quad
    assert region.quad[0] == pytest.approx(_photo_point(view, 0, 0), abs=0.012)


@pytest.mark.skipif(which("tesseract") is None, reason="requires local Tesseract")
@pytest.mark.parametrize(("view", "ruled"), [(_VIEWS[0], True), (_VIEWS[1], False)])
def test_reads_phone_photo_table_and_highlights_its_original_row(
    tmp_path: Path, monkeypatch, view, ruled: bool
) -> None:
    monkeypatch.setenv("PAPERPILOT_OCR_LANGUAGES", "eng")
    recognize = local_ocr._recognize
    readings = []

    def record_words(png, *, sparse):
        words = recognize(png, sparse=sparse)
        readings.append(
            [(word.text, round(word.confidence), word.box) for word in words]
        )
        return words

    monkeypatch.setattr(local_ocr, "_recognize", record_words)
    with pymupdf.open() as vector:
        page = vector.new_page(width=_SHEET_SIZE[0], height=_SHEET_SIZE[1])
        page.insert_text((40, 38), "Table 2: Claim labels", fontsize=16)
        if ruled:
            for y in (68, 112, 156, 200):
                page.draw_line((40, y), (420, y), width=1.2)
            for x in (40, 170, 300, 420):
                page.draw_line((x, 68), (x, 200), width=1.2)
        for y, cells in (
            (95, ("Fold", "REFUTES", "Total")),
            (139, ("Dev", "124.75", "300")),
            (183, ("Test", "65.31", "198")),
        ):
            for x, value in zip((52, 182, 312), cells, strict=True):
                page.insert_text((x, y), value, fontsize=16)
        # Render a readable camera input so this checks row and coordinate
        # recovery across OCR builds, including those with different resampling.
        scale = 2
        raster = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY
        )
    sheet = Image.frombytes("L", (raster.width, raster.height), raster.samples)
    photo = _photograph(sheet, view, scale)
    png = BytesIO()
    photo.save(png, format="PNG")
    path = tmp_path / "table-photo.pdf"
    with pymupdf.open() as scan:
        page = scan.new_page(width=_PHOTO_SIZE[0], height=_PHOTO_SIZE[1])
        page.insert_image(page.rect, stream=png.getvalue())
        scan.save(path)

    (section,) = parse_paper_pdf(path).sections
    assert section.ocr
    rows = [p for p in section.paragraphs if p.kind == "table"]
    assert [row.text for row in rows] == [
        "Table 2: Claim labels\nFold: Dev | REFUTES: 124.75 | Total: 300",
        "Table 2: Claim labels\nFold: Test | REFUTES: 65.31 | Total: 198",
    ], f"OCR readings: {readings!r}"
    first, second = (row.table_row_region for row in rows)
    assert first and first.quad and second and second.quad

    def inside(region, x, y):
        u, v = _photo_point(view, x, y)
        return all(
            (bx - ax) * (v - ay) > (by - ay) * (u - ax)
            for (ax, ay), (bx, by) in zip(
                region.quad, (*region.quad[1:], region.quad[0]), strict=True
            )
        )

    for x in (63, 202, 322):
        assert inside(first, x, 133) and inside(second, x, 177)
        assert not inside(first, x, 177) and not inside(second, x, 133)
