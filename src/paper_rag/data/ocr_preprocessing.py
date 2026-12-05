"""Conservative photometric and geometric correction for OCR inputs."""

from dataclasses import dataclass
from math import cos, radians, sin, tan

import numpy as np
from PIL import Image

from paper_rag.schemas import PageRegion


def _skew_angle(image: Image.Image) -> float:
    # Estimate horizontal alignment on a thumbnail, ignoring the page edges.
    thumbnail = image.copy()
    thumbnail.thumbnail((800, 800), Image.Resampling.BOX)
    pixels = np.asarray(thumbnail)
    height, width = pixels.shape
    pad = max(1, min(width, height) // 30)
    interior = pixels[pad:-pad, pad:-pad]
    if not interior.size:
        return 0.0
    ink = interior < int(np.percentile(interior, 85)) - 32
    ys, xs = np.nonzero(ink)
    if len(xs) < 150 or len(xs) > ink.size * 0.25:
        return 0.0
    centered_x = xs - interior.shape[1] / 2
    offset_y = ys + width

    def score(angle: float) -> float:
        profile = np.bincount(
            np.rint(offset_y - tan(radians(angle)) * centered_x).astype(int)
        )
        return float(profile @ profile)

    coarse = max(np.arange(-7.0, 7.01, 0.5), key=score)
    if abs(coarse) >= 7:
        return 0.0
    angle = max((float(coarse) + step / 10 for step in range(-4, 5)), key=score)
    return angle if abs(angle) >= 0.7 and score(angle) >= 1.1 * score(0.0) else 0.0


def _contrast_limits(image: Image.Image) -> tuple[int, int]:
    histogram = np.cumsum(image.histogram())
    dark, light = np.searchsorted(histogram, histogram[-1] * np.array([0.01, 0.85]))
    return int(dark), int(light)


@dataclass(frozen=True)
class PreparedRaster:
    image: Image.Image
    comparison: Image.Image | None
    original_size: tuple[int, int]
    angle: float

    def row_region(
        self, left: int, top: int, right: int, bottom: int
    ) -> PageRegion | None:
        width, height = self.original_size
        if not self.angle:
            return PageRegion(
                left=left / width,
                top=top / height,
                right=right / width,
                bottom=bottom / height,
            )
        angle = radians(self.angle)
        cosine, sine = cos(angle), sin(angle)
        center_x, center_y = self.image.width / 2, self.image.height / 2
        norm = []
        for x, y in ((left, top), (right, top), (right, bottom), (left, bottom)):
            x, y = x - center_x, y - center_y
            # Invert the rotation around the center of the displayed source.
            u = 0.5 + (x * cosine - y * sine) / width
            v = 0.5 + (x * sine + y * cosine) / height
            norm.append((min(1.0, max(0.0, u)), min(1.0, max(0.0, v))))
        tl, tr, br, bl = norm
        xs, ys = zip(*norm, strict=True)
        bounds = {"left": min(xs), "top": min(ys), "right": max(xs), "bottom": max(ys)}
        if bounds["left"] >= bounds["right"] or bounds["top"] >= bounds["bottom"]:
            return None
        try:
            return PageRegion(**bounds, quad=(tl, tr, br, bl))
        except ValueError:
            # A row cropped against the edge can have coincident vertices.
            return PageRegion(**bounds)


def prepare_raster(image: Image.Image) -> PreparedRaster:
    dark, light = _contrast_limits(image)
    stretch = 30 <= light - dark <= 140 and light >= 155
    lut = (
        [
            min(255, max(0, round(255 * (level - dark) / (light - dark))))
            for level in range(256)
        ]
        if stretch
        else None
    )
    angle = _skew_angle(image.point(lut) if lut else image)
    aligned = (
        image.rotate(
            angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=light
        )
        if angle
        else image
    )
    if lut:
        return PreparedRaster(aligned.point(lut), aligned, image.size, angle)
    return PreparedRaster(aligned, None, image.size, angle)
