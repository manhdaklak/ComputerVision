"""Counting objects in a binary mask with traditional methods.

Which method fits depends on how the objects lie (see docs/vision-processing-architecture.md):

- ``count.contours``: objects that do not touch;
- ``count.distance_peaks``: touching, roughly convex objects of similar size;
- ``count.area_estimate``: clusters of same-sized objects that cannot be separated.

Areas and distances in parameters are in pixels of the mask frame (after any crop or
resize), because that is the image the parameters are tuned on. Results are reported in
source-image coordinates.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from vision_processing.errors import InputValidationError
from vision_processing.imaging.frame import ImageFrame
from vision_processing.objects import (
    DetectedObject,
    ObjectSet,
    object_from_contour,
    reading_order,
)
from vision_processing.operations.base import OperationParams, mask_to_objects_operation

CATEGORY = "counting"
_LABEL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"

type Contour = NDArray[np.int32]


class ShapeFilterParams(OperationParams):
    label: str = Field(default="object", pattern=_LABEL_PATTERN)
    min_area: float = Field(default=20, ge=0, description="Smaller blobs are noise.")
    max_area: float | None = Field(default=None, gt=0)
    min_circularity: float = Field(
        default=0, ge=0, le=1, description="4*pi*area/perimeter^2: 1 for a disc, low for slivers."
    )
    max_aspect_ratio: float | None = Field(
        default=None, ge=1, description="Long side / short side of the rotated bounding box."
    )
    exclude_border: bool = Field(
        default=False, description="Drop objects touching the frame edge (cut-off parts)."
    )

    @model_validator(mode="after")
    def _area_range(self) -> "ShapeFilterParams":
        if self.max_area is not None and self.max_area < self.min_area:
            raise ValueError("max_area must be at least min_area")
        return self


@dataclass(frozen=True, slots=True)
class _Shape:
    contour: Contour
    area: float
    circularity: float
    aspect_ratio: float
    touches_border: bool

    @classmethod
    def measure(cls, contour: Contour, width: int, height: int) -> "_Shape":
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, closed=True))
        circularity = 4 * math.pi * area / perimeter**2 if perimeter > 0 else 0.0
        (_, _), (side_a, side_b), _ = cv2.minAreaRect(contour)
        short, long = sorted((side_a, side_b))
        x, y, w, h = cv2.boundingRect(contour)
        return cls(
            contour=contour,
            area=area,
            circularity=min(circularity, 1.0),
            aspect_ratio=long / short if short > 0 else math.inf,
            touches_border=x == 0 or y == 0 or x + w >= width or y + h >= height,
        )

    def passes(self, params: ShapeFilterParams) -> bool:
        return (
            self.area >= params.min_area
            and (params.max_area is None or self.area <= params.max_area)
            and self.circularity >= params.min_circularity
            and (params.max_aspect_ratio is None or self.aspect_ratio <= params.max_aspect_ratio)
            and not (params.exclude_border and self.touches_border)
        )

    def to_object(self, mask: ImageFrame, label: str, **extra: float | int) -> DetectedObject:
        return object_from_contour(
            self.contour,
            mask,
            label=label,
            attributes={
                "area_px": round(self.area, 2),
                "circularity": round(self.circularity, 3),
                "aspect_ratio": round(self.aspect_ratio, 3)
                if math.isfinite(self.aspect_ratio)
                else 0.0,
                **extra,
            },
        )


def _outer_contours(binary: NDArray[np.uint8]) -> list[Contour]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def _binary(mask: ImageFrame) -> NDArray[np.uint8]:
    return (np.asarray(mask.data) > 0).astype(np.uint8)


class ContourCountParams(ShapeFilterParams):
    pass


@mask_to_objects_operation("count.contours", category=CATEGORY, params=ContourCountParams)
def count_contours(mask: ImageFrame, params: ContourCountParams) -> ObjectSet:
    """One object per outer contour of the mask. Touching objects merge into one."""
    shapes = [
        _Shape.measure(contour, mask.width, mask.height)
        for contour in _outer_contours(_binary(mask))
    ]
    objects = [shape.to_object(mask, params.label) for shape in shapes if shape.passes(params)]
    return ObjectSet(reading_order(objects), len(objects), "count.contours@1", params.label)


class DistancePeaksParams(ShapeFilterParams):
    min_distance: int = Field(
        default=5, ge=1, le=200, description="Minimum distance between two object centres."
    )
    peak_ratio: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="A centre must be at least this fraction of the blob's thickest point; "
        "raise it if objects are split into pieces.",
    )


@mask_to_objects_operation("count.distance_peaks", category=CATEGORY, params=DistancePeaksParams)
def count_distance_peaks(mask: ImageFrame, params: DistancePeaksParams) -> ObjectSet:
    """Split touching objects: distance-transform peaks are centres, pixels join the nearest.

    Works like a watershed on the distance map for convex objects of similar size; it
    cannot separate heavily overlapping or strongly non-convex objects.
    """
    binary = _binary(mask)
    objects: list[DetectedObject] = []
    for blob in _outer_contours(binary):
        if cv2.contourArea(blob) < params.min_area:
            continue
        for piece in _split_blob(binary, blob, params):
            shape = _Shape.measure(piece, mask.width, mask.height)
            if shape.passes(params):
                objects.append(shape.to_object(mask, params.label))
    return ObjectSet(reading_order(objects), len(objects), "count.distance_peaks@1", params.label)


def _split_blob(
    binary: NDArray[np.uint8], blob: Contour, params: DistancePeaksParams
) -> list[Contour]:
    """Partition one connected blob into pieces around its distance peaks."""
    x, y, w, h = cv2.boundingRect(blob)
    pad = 1
    region = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
    # Only this blob: neighbouring blobs inside the bounding box must not attract pixels.
    cv2.drawContours(region, [blob - [x - pad, y - pad]], -1, 1, thickness=cv2.FILLED)
    region &= np.pad(binary[y : y + h, x : x + w], pad)

    distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    size = 2 * params.min_distance + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    is_peak = (distance == cv2.dilate(distance, kernel)) & (
        distance >= params.peak_ratio * distance.max()
    )
    is_peak &= region > 0
    seed_count, seeds = cv2.connectedComponents(is_peak.astype(np.uint8))
    offset = np.array([x - pad, y - pad])
    if seed_count <= 2:  # background + at most one seed: nothing to split
        return [blob]

    # Every pixel takes the label of its nearest seed (zero pixels of the input).
    _, nearest = cv2.distanceTransformWithLabels(
        np.where(seeds > 0, 0, 1).astype(np.uint8),
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_CCOMP,
    )
    pieces: list[Contour] = []
    for label in np.unique(nearest[region > 0]):
        piece = ((nearest == label) & (region > 0)).astype(np.uint8)
        pieces.extend(contour + offset for contour in _outer_contours(piece))
    return pieces


class AreaEstimateParams(OperationParams):
    label: str = Field(default="object", pattern=_LABEL_PATTERN)
    unit_area: float | None = Field(
        default=None,
        gt=0,
        description="Area of one object in mask pixels. When omitted it is the median area "
        "of round blobs (circularity >= single_circularity), assumed to be single objects.",
    )
    single_circularity: float = Field(default=0.8, gt=0, le=1)
    min_area: float = Field(default=20, ge=0)
    exclude_border: bool = False


@mask_to_objects_operation("count.area_estimate", category=CATEGORY, params=AreaEstimateParams)
def count_area_estimate(mask: ImageFrame, params: AreaEstimateParams) -> ObjectSet:
    """Estimate the count as total blob area / area of one object.

    Each blob reports ``estimated_count`` in its attributes. Accurate only for objects of
    near-equal size lying flat; stacked objects are undercounted.
    """
    shapes = [
        shape
        for shape in (
            _Shape.measure(contour, mask.width, mask.height)
            for contour in _outer_contours(_binary(mask))
        )
        if shape.area >= params.min_area and not (params.exclude_border and shape.touches_border)
    ]
    if not shapes:
        return ObjectSet((), 0, "count.area_estimate@1", params.label)

    unit = params.unit_area or _auto_unit_area(shapes, params.single_circularity)
    objects = [
        shape.to_object(
            mask,
            params.label,
            estimated_count=max(1, round(shape.area / unit)),
            unit_area_px=round(unit, 2),
        )
        for shape in shapes
    ]
    total = sum(int(obj.attributes["estimated_count"]) for obj in objects)
    return ObjectSet(reading_order(objects), total, "count.area_estimate@1", params.label)


def _auto_unit_area(shapes: list[_Shape], single_circularity: float) -> float:
    singles = [shape.area for shape in shapes if shape.circularity >= single_circularity]
    if not singles:
        raise InputValidationError(
            "Cannot infer the area of one object: no blob is round enough to be a single "
            "object. Set 'unit_area' or lower 'single_circularity'.",
            details={"operation": "count.area_estimate@1"},
        )
    return float(np.median(singles))


OPERATIONS = (count_contours, count_distance_peaks, count_area_estimate)
