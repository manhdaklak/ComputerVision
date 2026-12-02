"""Synthetic images with exactly known content, so tests can assert on results."""

import cv2
import numpy as np
from numpy.typing import NDArray

from vision_processing.imaging import ColorSpace, ImageFrame

Image = NDArray[np.uint8]


def gray_frame(data: Image) -> ImageFrame:
    return ImageFrame(data=data, color=ColorSpace.GRAY)


def bgr_frame(data: Image) -> ImageFrame:
    return ImageFrame(data=data, color=ColorSpace.BGR)


def dot_image(width: int, height: int, x: int, y: int, radius: int = 2) -> Image:
    """Black image with one white disc centred on (x, y)."""
    image = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(image, (x, y), radius, 255, thickness=-1)
    return image


def bright_centroid(image: Image) -> tuple[float, float]:
    """Intensity-weighted centroid of pixels brighter than mid-gray."""
    weights = np.where(image > 127, image, 0).astype(np.float64)
    if weights.ndim == 3:
        weights = weights.mean(axis=2)
    ys, xs = np.indices(weights.shape)
    total = weights.sum()
    assert total > 0, "no bright pixels found"
    return float((xs * weights).sum() / total), float((ys * weights).sum() / total)


def discs_image(
    width: int,
    height: int,
    centres: list[tuple[int, int]],
    radius: int,
    foreground: int = 200,
    background: int = 50,
) -> tuple[Image, Image]:
    """Discs on a flat background; returns (image, ground-truth 0/255 mask)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for centre in centres:
        cv2.circle(mask, centre, radius, 255, thickness=-1)
    image = np.where(mask > 0, foreground, background).astype(np.uint8)
    return image, mask


def encode(image: Image, extension: str = ".png") -> bytes:
    ok, buffer = cv2.imencode(extension, image)
    assert ok
    return buffer.tobytes()


def iou(mask_a: Image, mask_b: Image) -> float:
    a, b = mask_a > 0, mask_b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


TRAY_CORNERS = ((150.0, 120.0), (1050.0, 120.0), (1050.0, 780.0), (150.0, 780.0))


def tray_scene(
    seed: int,
    *,
    items: int = 30,
    contrast: int = 120,
    tray_level: int = 90,
    table_level: int = 60,
    rim: bool = True,
    gradient: bool = False,
    angle: float = 0.0,
    tilt: float = 0.0,
    noise: float = 6.0,
    corner_radius: int = 0,
) -> tuple[Image, list[tuple[float, float]], NDArray[np.float64]]:
    """1200x900 gray tray of separated elliptical parts on a table.

    Returns (image, part centres, tray corners), centres and corners in image pixels after
    the rotation (``angle``, degrees) and perspective ``tilt`` (fraction the top edge
    shrinks) are applied.
    """
    rng = np.random.default_rng(seed)
    height, width = 900, 1200
    image = np.full((height, width), float(table_level))
    corners = np.array(TRAY_CORNERS)
    # The rim is part of the tray: a brighter band just inside its outline.
    image[_rounded_rect(height, width, corners, corner_radius)] = tray_level + (50 if rim else 0)
    if rim:
        inner = corners + np.array([(12, 12), (-12, 12), (-12, -12), (12, -12)])
        image[_rounded_rect(height, width, inner, max(0, corner_radius - 12))] = tray_level
    centres: list[tuple[float, float]] = []
    while len(centres) < items:
        x, y = rng.uniform(220, 980), rng.uniform(190, 710)
        if all((x - a) ** 2 + (y - b) ** 2 > 62**2 for a, b in centres):
            centres.append((x, y))
    for x, y in centres:
        axes = (int(rng.uniform(20, 26)), int(rng.uniform(15, 20)))
        angle_deg = rng.uniform(0, 180)
        cv2.ellipse(image, (round(x), round(y)), axes, angle_deg, 0, 360, tray_level + contrast, -1)
    if gradient:
        image *= 0.6 + 0.6 * np.indices((height, width))[1] / width
    image = np.clip(image + rng.normal(0, noise, image.shape), 0, 255).astype(np.uint8)

    shrink = tilt * width / 2
    src = np.float32([(0, 0), (width, 0), (width, height), (0, height)])
    dst = np.float32([(shrink, 0), (width - shrink, 0), (width, height), (0, height)])
    matrix = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    rotation = np.vstack([cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0), [0, 0, 1]])
    matrix = rotation @ matrix
    image = cv2.warpPerspective(
        image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=table_level
    )

    def warp(points: NDArray[np.float64]) -> NDArray[np.float64]:
        mapped = cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix)
        return mapped.reshape(-1, 2)

    moved = [tuple(map(float, p)) for p in warp(np.array(centres))]
    return image, moved, warp(corners)  # type: ignore[return-value]


def _rounded_rect(
    height: int, width: int, corners: NDArray[np.float64], radius: int
) -> NDArray[np.bool_]:
    """Mask of an axis-aligned rectangle (given by its corners) with rounded corners."""
    (x0, y0), (x1, y1) = corners[0].astype(int), corners[2].astype(int)
    mask = np.zeros((height, width), np.uint8)
    cv2.rectangle(mask, (x0 + radius, y0), (x1 - radius, y1), 255, -1)
    cv2.rectangle(mask, (x0, y0 + radius), (x1, y1 - radius), 255, -1)
    for cx, cy in (
        (x0 + radius, y0 + radius),
        (x1 - radius, y0 + radius),
        (x1 - radius, y1 - radius),
        (x0 + radius, y1 - radius),
    ):
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    return mask > 0
