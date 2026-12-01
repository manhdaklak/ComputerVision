"""Detected objects, always expressed in source-image coordinates.

Operations find shapes on a processed frame (cropped, resized, warped); they convert each
shape here so every downstream consumer, and the API, sees original-image coordinates.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import cv2
import numpy as np
from numpy.typing import NDArray

from vision_processing.imaging.frame import ImageFrame

type Point = tuple[float, float]
type AttributeValue = float | int | str | bool


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True, slots=True)
class DetectedObject:
    label: str
    polygon: tuple[Point, ...]
    area: float
    """Polygon area in source pixels (outline through pixel centres, so a little below
    the pixel count for small objects)."""
    bbox: BoundingBox
    centroid: Point
    kind: str = "object"
    confidence: float | None = None
    attributes: Mapping[str, AttributeValue] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class ObjectSet:
    """Objects found by one operation, plus the count it reports.

    ``count`` usually equals ``len(objects)``, but estimators (e.g. area-based counting)
    report more items than they can outline individually.
    """

    objects: tuple[DetectedObject, ...]
    count: int
    method: str
    label: str


def object_from_contour(
    contour: NDArray[np.integer] | NDArray[np.floating],
    frame: ImageFrame,
    *,
    label: str,
    kind: str = "object",
    attributes: Mapping[str, AttributeValue] | None = None,
) -> DetectedObject:
    """Build an object from an OpenCV contour found on ``frame``."""
    source = frame.to_source_points(np.asarray(contour, dtype=np.float64).reshape(-1, 2))
    polygon = source.astype(np.float32).reshape(-1, 1, 2)
    moments = cv2.moments(polygon)
    if moments["m00"] != 0:
        centroid = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
    else:  # degenerate outline (a line or a point): use the vertex mean
        centroid = (float(source[:, 0].mean()), float(source[:, 1].mean()))
    x_min, y_min = source.min(axis=0)
    x_max, y_max = source.max(axis=0)
    return DetectedObject(
        label=label,
        kind=kind,
        polygon=tuple((round(float(x), 2), round(float(y), 2)) for x, y in source),
        area=round(abs(float(cv2.contourArea(polygon))), 2),
        bbox=BoundingBox(
            x=round(float(x_min), 2),
            y=round(float(y_min), 2),
            width=round(float(x_max - x_min), 2),
            height=round(float(y_max - y_min), 2),
        ),
        centroid=(round(float(centroid[0]), 2), round(float(centroid[1]), 2)),
        attributes=MappingProxyType(dict(attributes or {})),
    )


def reading_order(objects: list[DetectedObject]) -> tuple[DetectedObject, ...]:
    """Sort top-to-bottom, then left-to-right, so results are stable between runs."""
    return tuple(sorted(objects, key=lambda obj: (obj.centroid[1], obj.centroid[0])))
