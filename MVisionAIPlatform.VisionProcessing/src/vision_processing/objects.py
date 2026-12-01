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
    """Area in source pixels (see object_from_outline for the conventions)."""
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


def object_from_outline(
    outline: NDArray[np.integer] | NDArray[np.floating],
    frame: ImageFrame,
    *,
    label: str,
    kind: str = "object",
    edges: bool = False,
    pixel_area: float | None = None,
    attributes: Mapping[str, AttributeValue] | None = None,
) -> DetectedObject:
    """Build an object from an outline on ``frame``, reported in source coordinates.

    Conventions (matching how boxes are usually labelled):

    - ``bbox`` covers whole pixels: a 12 px wide object has ``width == 12`` and ``x`` is
      the index of its leftmost pixel, at any processing scale;
    - ``area`` is in source pixels: the pixel count when known (holes excluded), scaled by
      the frame-to-source area ratio;
    - ``centroid`` and ``polygon`` use pixel indices (pixel ``i`` is centred on ``i``).

    ``edges=False`` means the outline runs through pixel centres (OpenCV contours);
    ``edges=True`` means it lies on pixel edges (detector boxes, rectangular regions).
    """
    points = np.asarray(outline, dtype=np.float64).reshape(-1, 2)
    if edges:
        points = points - 0.5  # edge coordinates to pixel-index coordinates
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
    else:
        left, top = points.min(axis=0) - 0.5
        right, bottom = points.max(axis=0) + 0.5

    box = np.array([(left, top), (right, top), (right, bottom), (left, bottom)])
    mapped = frame.to_source_points(np.vstack([box, points]))  # one mapping call
    corners, source = mapped[:4], mapped[4:]
    src_left, src_top = corners.min(axis=0)
    src_right, src_bottom = corners.max(axis=0)

    polygon = source.astype(np.float32).reshape(-1, 1, 2)
    frame_polygon_area = abs(float(cv2.contourArea(points.astype(np.float32))))
    source_polygon_area = abs(float(cv2.contourArea(polygon)))
    if frame_polygon_area > 1e-6:
        ratio = source_polygon_area / frame_polygon_area
    else:  # degenerate outline: use the local scale of the transform
        ratio = abs(float(np.linalg.det(np.linalg.inv(frame.transform)[:2, :2])))
    if pixel_area is None:
        perimeter = float(cv2.arcLength(points.astype(np.float32), closed=True))
        # An outline through pixel centres misses half a pixel all round (exact for boxes).
        pixel_area = frame_polygon_area if edges else frame_polygon_area + perimeter / 2 + 1

    moments = cv2.moments(polygon)
    if moments["m00"] != 0:
        centroid = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
    else:  # a line or a point: use the vertex mean
        centroid = (float(source[:, 0].mean()), float(source[:, 1].mean()))
    return DetectedObject(
        label=label,
        kind=kind,
        polygon=tuple((round(float(x), 2), round(float(y), 2)) for x, y in source),
        area=round(pixel_area * ratio, 2),
        bbox=BoundingBox(
            x=round(float(src_left) + 0.5, 2),
            y=round(float(src_top) + 0.5, 2),
            width=round(float(src_right - src_left), 2),
            height=round(float(src_bottom - src_top), 2),
        ),
        centroid=(round(float(centroid[0]), 2), round(float(centroid[1]), 2)),
        attributes=MappingProxyType(dict(attributes or {})),
    )


def reading_order(objects: list[DetectedObject]) -> tuple[DetectedObject, ...]:
    """Sort top-to-bottom, then left-to-right, so results are stable between runs."""
    return tuple(sorted(objects, key=lambda obj: (obj.centroid[1], obj.centroid[0])))
