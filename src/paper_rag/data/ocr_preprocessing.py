"""Conservative photometric and geometric correction for OCR inputs."""

from dataclasses import dataclass
from math import cos, radians, sin, tan

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

from paper_rag.schemas import PageRegion


def _refine_corners(
    pixels: NDArray[np.uint8],
    corners: NDArray[np.float64],
    inward: NDArray[np.float64],
    offset: float,
    threshold: float,
) -> NDArray[np.float64] | None:
    sides = np.roll(corners, -1, axis=0) - corners
    fractions = np.linspace(0.1, 0.9, 31)
    offsets = np.linspace(-offset, offset, 21)
    centers = corners[:, None] + sides[:, None] * fractions[None, :, None]
    samples = centers[:, :, None] + offsets[None, None, :, None] * inward[:, None, None]
    x, y = samples.transpose(3, 0, 1, 2)
    x0, y0 = x.astype(int), y.astype(int)
    dx, dy = x - x0, y - y0
    levels = (1 - dy) * ((1 - dx) * pixels[y0, x0] + dx * pixels[y0, x0 + 1]) + dy * (
        (1 - dx) * pixels[y0 + 1, x0] + dx * pixels[y0 + 1, x0 + 1]
    )
    positions = []
    equations = []
    for corner, side, normal, traces in zip(
        corners, sides, inward, levels, strict=True
    ):
        good = (traces[:, 0] < threshold) & (traces[:, -1] > threshold)
        if np.mean(good) < 0.88:
            return None
        traces = traces[good]
        crossing = np.argmax(traces >= threshold, axis=1)
        samples_before = traces[np.arange(len(traces)), crossing - 1]
        samples_after = traces[np.arange(len(traces)), crossing]
        fraction = (threshold - samples_before) / (samples_after - samples_before)
        shifts = offsets[crossing - 1] + fraction * (offsets[1] - offsets[0])
        along = fractions[good]
        slope, intercept = np.polyfit(along, shifts, 1)
        close = np.abs(shifts - (slope * along + intercept)) < 1.25
        if np.mean(close) < 0.88:
            return None
        slope, intercept = np.polyfit(along[close], shifts[close], 1)
        line = normal - slope * side / (side @ side)
        equations.append(line)
        positions.append(line @ corner + intercept)
    # Intersect each fitted side with the previous one in clockwise order.
    return np.array(
        [
            np.linalg.solve(
                [equations[i - 1], equations[i]], [positions[i - 1], positions[i]]
            )
            for i in range(4)
        ]
    )


def _corners_at_threshold(
    pixels: NDArray[np.uint8], threshold: float
) -> NDArray[np.float64] | None:
    height, width = pixels.shape
    bright = pixels > threshold
    y, x = np.nonzero(bright)
    if not x.size:
        return None
    diagonal, opposite = x + y, x - y
    extremes = [
        diagonal.argmin(),
        opposite.argmax(),
        diagonal.argmax(),
        opposite.argmin(),
    ]
    corners = np.column_stack((x[extremes], y[extremes])).astype(float)
    offset = max(3.0, min(width, height) * 0.009)
    if np.any(corners < offset) or np.any(
        corners >= np.array([width - 1, height - 1]) - offset
    ):
        return None
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    if np.any(lengths < 0.33 * np.array([width, height, width, height])):
        return None
    unit = sides / lengths[:, None]
    # In screen coordinates, the inward normal of a clockwise side is (-y, x).
    inward = np.column_stack((-unit[:, 1], unit[:, 0]))
    if np.any(np.sum(np.roll(unit, -1, axis=0) * inward, axis=1) < 0.45):
        return None
    if np.max(np.linalg.norm(unit + np.roll(unit, -2, axis=0), axis=1)) < 0.045:
        return None
    try:
        fitted = _refine_corners(pixels, corners, inward, offset, threshold)
    except np.linalg.LinAlgError:
        return None
    if (
        fitted is None
        or np.any(np.linalg.norm(fitted - corners, axis=1) > 2 * offset)
        or np.any(fitted < 0)
        or np.any(fitted >= (width - 1, height - 1))
    ):
        return None
    return fitted + 0.5


def _paper_corners(image: Image.Image) -> NDArray[np.float64] | None:
    # Find a complete bright sheet on a darker surround. Use a small image so
    # detection costs little on ordinary scans and screenshots.
    thumbnail = image.copy()
    thumbnail.thumbnail((640, 640), Image.Resampling.BOX)
    if min(thumbnail.size) < 96:
        return None
    pixels = np.asarray(thumbnail.filter(ImageFilter.GaussianBlur(1.25)))
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    background, paper = float(np.median(border)), float(np.percentile(pixels, 85))
    if paper < 145 or paper - background < 50:
        return None
    # A brighter cutoff can exclude reflections when the surround is uneven.
    for fraction in (0.5, 0.6, 2 / 3):
        threshold = background + fraction * (paper - background)
        corners = _corners_at_threshold(pixels, threshold)
        if corners is not None:
            return corners * (np.asarray(image.size) / thumbnail.size)
    return None


def _camera_aspect(
    projection: NDArray[np.float64],
    size: tuple[int, int],
    photo_size: tuple[int, int],
) -> float | None:
    x, y = projection[:, 0] * size[0], projection[:, 1] * size[1]
    convergence = x[2] * y[2]
    if abs(convergence) < 0.001:
        return None
    center = np.asarray(photo_size) / 2
    horizontal = x[:2] - center * x[2]
    vertical = y[:2] - center * y[2]
    # The two sheet axes are perpendicular after undoing the focal scale
    # of a centered, square-pixel camera.
    focal_squared = -(horizontal @ vertical) / convergence
    longest = max(photo_size)
    if not (0.4 * longest) ** 2 <= focal_squared <= (3 * longest) ** 2:
        return None
    width_squared = horizontal @ horizontal + focal_squared * x[2] ** 2
    height_squared = vertical @ vertical + focal_squared * y[2] ** 2
    return float(np.sqrt(width_squared / height_squared))


def _rectify(
    image: Image.Image,
) -> tuple[Image.Image, NDArray[np.float64] | None]:
    corners = _paper_corners(image)
    if corners is None:
        return image, None
    top, right, bottom, left = np.linalg.norm(
        np.roll(corners, -1, axis=0) - corners, axis=1
    )
    width, height = np.minimum((max(top, bottom), max(left, right)), max(image.size))
    size = round(width), round(height)
    # Solve for the coordinates Pillow samples on the source photo at each
    # output pixel. Reuse the same mapping for citation corners.
    equations = []
    for (x, y), (u, v) in zip(
        ((0, 0), (size[0], 0), size, (0, size[1])), corners, strict=True
    ):
        equations.extend(
            ((x, y, 1, 0, 0, 0, -x * u, -y * u), (0, 0, 0, x, y, 1, -x * v, -y * v))
        )
    try:
        coefficients = np.linalg.solve(equations, corners.flatten())
    except np.linalg.LinAlgError:
        return image, None
    to_original = np.append(coefficients, 1).reshape(3, 3)
    aspect = _camera_aspect(to_original, size, image.size)
    if aspect and 0.65 <= aspect * size[1] / size[0] <= 1.55:
        dimensions = (
            (width, width / aspect) if width >= height else (height * aspect, height)
        )
        # Keep some sampling headroom for distant characters without
        # exceeding the input image's longest edge.
        scale = min(1.2, max(image.size) / max(dimensions))
        revised = tuple(round(edge * scale) for edge in dimensions)
        to_original = to_original @ np.diag(
            [size[0] / revised[0], size[1] / revised[1], 1]
        )
        size = revised
    rectified = image.transform(
        size,
        Image.Transform.PERSPECTIVE,
        to_original.ravel()[:8],
        resample=Image.Resampling.BICUBIC,
    )
    return rectified, to_original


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
    to_original: NDArray[np.float64] | None

    @property
    def perspective_corrected(self) -> bool:
        return self.to_original is not None and bool(np.any(self.to_original[2, :2]))

    def row_region(
        self, left: int, top: int, right: int, bottom: int
    ) -> PageRegion | None:
        width, height = self.original_size
        if self.to_original is None:
            return PageRegion(
                left=left / width,
                top=top / height,
                right=right / width,
                bottom=bottom / height,
            )
        norm = []
        for x, y in ((left, top), (right, top), (right, bottom), (left, bottom)):
            u, v, scale = self.to_original @ (x, y, 1)
            norm.append(
                (
                    min(1.0, max(0.0, u / scale / width)),
                    min(1.0, max(0.0, v / scale / height)),
                )
            )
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
    original_size = image.size
    image, to_original = _rectify(image)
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
    aligned = image
    if angle:
        aligned = image.rotate(
            angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=light
        )
        cosine, sine = cos(radians(angle)), sin(radians(angle))
        x, y = aligned.width / 2, aligned.height / 2
        rotation_back = np.array(
            [
                [cosine, -sine, image.width / 2 - cosine * x + sine * y],
                [sine, cosine, image.height / 2 - sine * x - cosine * y],
                [0, 0, 1],
            ]
        )
        to_original = (
            rotation_back if to_original is None else to_original @ rotation_back
        )
    if lut:
        return PreparedRaster(aligned.point(lut), aligned, original_size, to_original)
    return PreparedRaster(aligned, None, original_size, to_original)
