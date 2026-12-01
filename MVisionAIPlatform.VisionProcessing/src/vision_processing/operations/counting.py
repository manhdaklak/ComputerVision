"""Counting objects in a binary mask with traditional methods.

Which method fits depends on how the objects lie (see README, "Chọn phương pháp đếm"):

- ``count.contours``: objects that do not touch;
- ``count.distance_peaks``: touching, roughly convex objects;
- ``count.area_estimate``: clusters of same-sized objects that cannot be separated.

Blobs are 8-connected components of the mask, so an object lying inside the hole of
another (a nut inside a washer) is still its own blob. Areas and distances in parameters
are in pixels of the mask frame (after any crop or resize); results are in source-image
coordinates.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from vision_processing.errors import InputValidationError
from vision_processing.imaging.frame import ImageFrame
from vision_processing.objects import DetectedObject, ObjectSet, object_from_outline, reading_order
from vision_processing.operations.base import OperationParams, mask_to_objects_operation

CATEGORY = "counting"
_LABEL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"

type Contour = NDArray[np.int32]


class ShapeFilterParams(OperationParams):
    label: str = Field(default="object", pattern=_LABEL_PATTERN)
    min_area: float = Field(default=20, ge=0, description="Pixels; smaller blobs are noise.")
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
    def _area_range(self) -> Self:
        if self.max_area is not None and self.max_area < self.min_area:
            raise ValueError("max_area must be at least min_area")
        return self


@dataclass(frozen=True, slots=True)
class _Blob:
    """One connected piece of foreground, in mask-frame coordinates."""

    contour: Contour
    pixel_area: int
    circularity: float
    aspect_ratio: float
    touches_border: bool

    @classmethod
    def from_crop(
        cls, crop: NDArray[np.uint8], x: int, y: int, frame_width: int, frame_height: int
    ) -> Self:
        contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea) + np.array([x, y], dtype=np.int32)
        pixel_area = int(np.count_nonzero(crop))
        perimeter = float(cv2.arcLength(contour, closed=True)) + math.pi  # pixel-edge length
        (_, _), (side_a, side_b), _ = cv2.minAreaRect(contour)
        short, long = sorted((side_a + 1, side_b + 1))  # pixel extents, not centre spans
        height, width = crop.shape
        return cls(
            contour=contour,
            pixel_area=pixel_area,
            circularity=min(4 * math.pi * pixel_area / perimeter**2, 1.0),
            aspect_ratio=long / short,
            touches_border=x == 0
            or y == 0
            or x + width >= frame_width
            or y + height >= frame_height,
        )

    def passes(self, params: ShapeFilterParams) -> bool:
        return (
            self.pixel_area >= params.min_area
            and (params.max_area is None or self.pixel_area <= params.max_area)
            and self.circularity >= params.min_circularity
            and (params.max_aspect_ratio is None or self.aspect_ratio <= params.max_aspect_ratio)
            and not (params.exclude_border and self.touches_border)
        )

    def to_object(self, mask: ImageFrame, label: str, **extra: float | int) -> DetectedObject:
        return object_from_outline(
            self.contour,
            mask,
            label=label,
            pixel_area=self.pixel_area,
            attributes={
                "area_px": self.pixel_area,
                "circularity": round(self.circularity, 3),
                "aspect_ratio": round(self.aspect_ratio, 3),
                **extra,
            },
        )


@dataclass(frozen=True, slots=True)
class _Component:
    x: int
    y: int
    crop: NDArray[np.uint8]
    """0/1 mask of this component only, cropped to its bounding box."""


def _components(mask: ImageFrame, min_area: float) -> Iterator[_Component]:
    """Connected components at least ``min_area`` pixels, filtered before any shape work."""
    binary = (np.asarray(mask.data) > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < max(min_area, 1):
            continue
        crop = (labels[y : y + h, x : x + w] == label).astype(np.uint8)
        yield _Component(int(x), int(y), crop)


def outer_contours(binary: NDArray[np.uint8]) -> list[Contour]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


class ContourCountParams(ShapeFilterParams):
    pass


@mask_to_objects_operation("count.contours", category=CATEGORY, params=ContourCountParams)
def count_contours(mask: ImageFrame, params: ContourCountParams) -> ObjectSet:
    """One object per connected blob of the mask. Touching objects merge into one."""
    objects = []
    for component in _components(mask, params.min_area):
        blob = _Blob.from_crop(component.crop, component.x, component.y, mask.width, mask.height)
        if blob.passes(params):
            objects.append(blob.to_object(mask, params.label))
    return ObjectSet(reading_order(objects), len(objects), "count.contours@1", params.label)


class DistancePeaksParams(ShapeFilterParams):
    min_distance: int = Field(
        default=5,
        ge=1,
        le=1000,
        description="Minimum distance between two object centres, about half the diameter.",
    )
    peak_ratio: float = Field(
        default=0.3,
        gt=0,
        le=1,
        description="Ignore centres thinner than this fraction of the blob's thickest point.",
    )
    separation: float = Field(
        default=0.3,
        gt=0,
        lt=1,
        description="How deep the neck between two objects must be, as a fraction of the "
        "thinner one's thickness. Raise it if one object is split; lower it if touching "
        "objects stay merged.",
    )


@mask_to_objects_operation("count.distance_peaks", category=CATEGORY, params=DistancePeaksParams)
def count_distance_peaks(mask: ImageFrame, params: DistancePeaksParams) -> ObjectSet:
    """Split touching objects at the necks of the distance map (a watershed with merging).

    Candidate centres are maxima of the distance to the background; pixels join their
    nearest centre; two neighbouring pieces stay separate only if the neck between them
    is markedly thinner than the pieces. Elongated, rotated or ring-shaped objects
    therefore stay whole. Heavily overlapping clusters (more than ~20 % of the diameter)
    tend to merge; count those with ``count.area_estimate``.
    """
    objects = []
    for component in _components(mask, params.min_area):
        for x, y, crop in _split(component, params):
            blob = _Blob.from_crop(crop, x, y, mask.width, mask.height)
            if blob.passes(params):
                objects.append(blob.to_object(mask, params.label))
    return ObjectSet(reading_order(objects), len(objects), "count.distance_peaks@1", params.label)


def _split(
    component: _Component, params: DistancePeaksParams
) -> list[tuple[int, int, NDArray[np.uint8]]]:
    """Pieces of one component as (x, y, crop) in frame coordinates."""
    region = np.pad(component.crop, 1)
    distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    seeds = _seeds(distance, region, params)
    if len(seeds) <= 1:
        return [(component.x, component.y, component.crop)]

    markers = np.ones_like(region)
    for row, col, _ in seeds:
        markers[row, col] = 0
    _, nearest = cv2.distanceTransformWithLabels(
        markers, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
    )
    lookup = np.full(int(nearest.max()) + 1, -1, dtype=np.int64)
    for index, (row, col, _) in enumerate(seeds):
        lookup[nearest[row, col]] = index
    piece = np.where(region > 0, lookup[nearest], -1)

    group = _merge_shallow_necks(piece, distance, np.array([v for _, _, v in seeds]), params)
    owner = np.where(piece >= 0, group[np.maximum(piece, 0)], -1)

    # Sort pixels by owner once instead of scanning the region for every group.
    rows, cols = np.nonzero(owner >= 0)
    owners = owner[rows, cols]
    order = np.argsort(owners, kind="stable")
    rows, cols, owners = rows[order], cols[order], owners[order]
    starts = np.flatnonzero(np.concatenate(([True], owners[1:] != owners[:-1])))
    pieces = []
    for start, stop in zip(starts, [*starts[1:], len(owners)], strict=True):
        piece_rows, piece_cols = rows[start:stop], cols[start:stop]
        top, left = int(piece_rows.min()), int(piece_cols.min())
        crop = np.zeros(
            (int(piece_rows.max()) - top + 1, int(piece_cols.max()) - left + 1), dtype=np.uint8
        )
        crop[piece_rows - top, piece_cols - left] = 1
        # -1 undoes the padding added around the component.
        pieces.append((component.x + left - 1, component.y + top - 1, crop))
    return pieces


def _seeds(
    distance: NDArray[np.float32], region: NDArray[np.uint8], params: DistancePeaksParams
) -> list[tuple[int, int, float]]:
    """Local maxima, thinned so no two are closer than ``min_distance``."""
    kernel = np.ones((3, 3), np.uint8)
    candidates = (
        (distance == cv2.dilate(distance, kernel))
        & (distance >= params.peak_ratio * distance.max())
        & (region > 0)
    )
    _, plateaus = cv2.connectedComponents(candidates.astype(np.uint8))
    rows, cols = np.nonzero(plateaus)
    # One representative pixel per plateau, without scanning the region per plateau.
    _, first = np.unique(plateaus[rows, cols], return_index=True)
    points = [(int(rows[i]), int(cols[i]), float(distance[rows[i], cols[i]])) for i in first]
    points.sort(key=lambda p: -p[2])
    accepted: list[tuple[int, int, float]] = []
    taken = np.empty((0, 2))
    limit = params.min_distance**2
    for row, col, value in points:
        if len(taken) == 0 or (((taken - (row, col)) ** 2).sum(axis=1) >= limit).all():
            accepted.append((row, col, value))
            taken = np.vstack([taken, (row, col)])
    return accepted


def _merge_shallow_necks(
    piece: NDArray[np.int64],
    distance: NDArray[np.float32],
    peaks: NDArray[np.float64],
    params: DistancePeaksParams,
) -> NDArray[np.int64]:
    """Group pieces whose shared border is nearly as thick as the thinner piece."""
    saddles: dict[tuple[int, int], float] = {}
    for a, b, da, db in (
        (piece[:, :-1], piece[:, 1:], distance[:, :-1], distance[:, 1:]),
        (piece[:-1, :], piece[1:, :], distance[:-1, :], distance[1:, :]),
    ):
        border = (a >= 0) & (b >= 0) & (a != b)
        if not border.any():
            continue
        low = np.minimum(a[border], b[border])
        high = np.maximum(a[border], b[border])
        height = np.minimum(da[border], db[border])
        keys = low * len(peaks) + high
        order = np.lexsort((-height, keys))
        keys, height = keys[order], height[order]
        first = np.concatenate(([True], keys[1:] != keys[:-1]))
        for key, value in zip(keys[first], height[first], strict=True):
            pair = (int(key // len(peaks)), int(key % len(peaks)))
            saddles[pair] = max(saddles.get(pair, 0.0), float(value))

    parent = np.arange(len(peaks))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    # Highest necks first: two groups join when the neck between them is nearly as thick
    # as the thinner group's centre (like merging watershed basins by their depth).
    for (a, b), height in sorted(saddles.items(), key=lambda item: -item[1]):
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        thinner, thicker = (ra, rb) if (peaks[ra], ra) < (peaks[rb], rb) else (rb, ra)
        if height >= (1 - params.separation) * peaks[thinner]:
            parent[thinner] = thicker
    return np.array([root(i) for i in range(len(peaks))])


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
    """Estimate the count as blob area / area of one object, rounded per blob.

    Blobs under half an object are ignored. Each kept blob reports ``estimated_count``.
    Accurate only for objects of near-equal size lying flat; stacked objects are
    undercounted.
    """
    blobs = [
        blob
        for blob in (
            _Blob.from_crop(c.crop, c.x, c.y, mask.width, mask.height)
            for c in _components(mask, params.min_area)
        )
        if not (params.exclude_border and blob.touches_border)
    ]
    if not blobs:
        return ObjectSet((), 0, "count.area_estimate@1", params.label)

    unit = params.unit_area or _auto_unit_area(blobs, params.single_circularity)
    objects = []
    for blob in blobs:
        estimate = round(blob.pixel_area / unit)
        if estimate >= 1:
            objects.append(
                blob.to_object(
                    mask, params.label, estimated_count=estimate, unit_area_px=round(unit, 2)
                )
            )
    total = sum(int(obj.attributes["estimated_count"]) for obj in objects)
    return ObjectSet(reading_order(objects), total, "count.area_estimate@1", params.label)


def _auto_unit_area(blobs: list[_Blob], single_circularity: float) -> float:
    singles = [blob.pixel_area for blob in blobs if blob.circularity >= single_circularity]
    if not singles:
        raise InputValidationError(
            "Cannot infer the area of one object: no blob is round enough to be a single "
            "object. Set 'unit_area' or lower 'single_circularity'.",
            details={"operation": "count.area_estimate@1"},
        )
    return float(np.median(singles))


OPERATIONS = (count_contours, count_distance_peaks, count_area_estimate)
