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
