"""Tray localisation: find the tray, rectify it, and cut away its rim.

Counting must only look inside the tray: the rim and the step between tray floor and
table otherwise segment as parts. The output frame keeps the warp in its transform, so
objects found later are still reported in source-image coordinates.
"""

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Self

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from vision_processing.errors import InputValidationError, TrayNotFoundError
from vision_processing.imaging.frame import ColorSpace, ImageFrame
from vision_processing.operations.base import (
    ExecutionContext,
    OperationParams,
    Port,
    PortKind,
    operation,
)
from vision_processing.operations.preprocess import convert_color
from vision_processing.operations.transform import Point, check_output_size

_IMAGE = Port("image", PortKind.IMAGE)
_BORDER_MARGIN = 2  # px; an outline this close to the edge is treated as cut off
_CLOSE_SIZE = 7  # bridges small gaps in the tray outline, e.g. where a part touches it
_MAX_CANDIDATES = 5  # outlines tried, largest first
_CORNER_SKIP = 0.15  # fraction of each side ignored at both ends (rounded corners)
_SIDE_BAND = 0.25  # outline points this close to a side (fraction of its length)
_MIN_SIDE_POINTS = 10
_REFITS = 4
_MIN_TOLERANCE = 2.0  # px; points this close to a line always count as on it
_LINE_TOLERANCE = 0.01  # fraction of the side length
_COVERAGE_BINS = 50
_MIN_COVERAGE = 0.6  # share of a side's middle that must lie on its fitted line
_SQUARE_TOLERANCE = 0.05  # sides closer than this in length count as equal

type Quad = NDArray[np.float64]  # (4, 2) corners: top-left, top-right, bottom-right, bottom-left


class LocateMode(StrEnum):
    AUTO = "auto"
    FIXED = "fixed"


class LocateParams(OperationParams):
    mode: LocateMode = Field(
        default=LocateMode.AUTO,
        description="'auto' finds the tray outline; 'fixed' uses 'points' (most stable when "
        "the tray sits in a fixture).",
    )
    points: tuple[Point, Point, Point, Point] | None = Field(
        default=None,
        description="Fixed mode: tray corners top-left, top-right, bottom-right, bottom-left, "
        "in this image's pixels.",
    )
    inset: float = Field(
        default=0.03, ge=0, lt=0.4, description="Fraction cut from each side to drop the rim."
    )
    min_area: float = Field(
        default=0.05, gt=0, le=1, description="Smallest tray, as a fraction of the image."
    )
    max_area: float = Field(
        default=0.98, gt=0, le=1, description="Largest tray, as a fraction of the image."
    )
    max_shape_error: float = Field(
        default=0.1,
        gt=0,
        le=0.5,
        description="Allowed area difference between the outline and its quadrilateral.",
    )
    aspect_ratio: float | None = Field(
        default=None, ge=1, le=20, description="Expected long side / short side of the tray."
    )
    aspect_tolerance: float = Field(
        default=0.1, gt=0, le=1, description="Relative tolerance on aspect_ratio."
    )
    edge_threshold: int = Field(
        default=30,
        ge=1,
        le=255,
        description="Auto mode: weakest tray-to-table edge (Canny lower threshold); lower it "
        "for trays that barely differ from the table.",
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.mode is LocateMode.FIXED) != (self.points is not None):
            raise ValueError("'points' is required in fixed mode and not allowed in auto mode")
        if self.min_area >= self.max_area:
            raise ValueError("min_area must be below max_area")
        return self


@operation(
    "tray.locate",
    category="tray",
    params=LocateParams,
    inputs=(_IMAGE,),
    outputs=(_IMAGE,),
)
def locate(
    inputs: Mapping[str, Any], params: LocateParams, context: ExecutionContext
) -> dict[str, Any]:
    """Find the tray (or take fixed corners), warp it upright and cut away the rim.

    Auto mode returns the tray landscape (long side horizontal). Stops with TRAY_NOT_FOUND
    when no tray of the expected size and shape is fully visible, rather than counting
    the wrong region.
    """
    frame: ImageFrame = inputs["image"]
    if params.points is not None:
        corners = np.asarray(params.points, dtype=np.float64)
        inside = (corners >= 0).all() and (corners <= (frame.width, frame.height)).all()
        if not inside:
            raise InputValidationError(
                "Fixed tray corners lie outside the image.",
                details={"image": {"width": frame.width, "height": frame.height}},
            )
        _check_aspect(corners, params)
        return {"image": _rectify(frame, corners, params, context.max_output_pixels)}
    corners, outline = _find_tray(frame, params)
    rectified = _rectify(frame, corners, params, context.max_output_pixels)
    return {"image": _mask_outside(frame, rectified, outline, params.inset)}


def _not_found(message: str, reason: str, **details: Any) -> TrayNotFoundError:
    return TrayNotFoundError(f"Tray not found: {message}", details={"reason": reason, **details})


def _find_tray(frame: ImageFrame, params: LocateParams) -> tuple[Quad, NDArray[np.int32]]:
    """Corners and outline of the tray: the largest outline, if it passes every check.

    Smaller outlines are tried only when ``aspect_ratio`` is set: without a shape to
    recognise the tray by, a sheet of paper next to a tray that is cut off by the image
    border would be taken for the tray and counted silently.
    """
    gray = np.asarray(convert_color(frame, ColorSpace.GRAY).data)
    # Edges rather than a threshold: the tray may be brighter or darker than the table,
    # and bright parts inside it would pull a global threshold away from the tray.
    edges = cv2.Canny(
        cv2.GaussianBlur(gray, (5, 5), 0), params.edge_threshold, 2 * params.edge_threshold
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_CLOSE_SIZE, _CLOSE_SIZE))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise _not_found("no tray outline in the image.", "no_outline")
    areas = [float(cv2.contourArea(cv2.convexHull(contour))) for contour in contours]
    order = sorted(range(len(contours)), key=lambda index: -areas[index])
    first_failure: TrayNotFoundError | None = None
    tried = _MAX_CANDIDATES if params.aspect_ratio is not None else 1
    for index in order[:tried]:
        try:
            corners = _check_candidate(contours[index], areas[index], gray.shape, params)
            return corners, contours[index]
        except TrayNotFoundError as failure:
            first_failure = first_failure or failure
    assert first_failure is not None
    raise first_failure


def _check_candidate(
    contour: NDArray[np.int32], area: float, shape: tuple[int, ...], params: LocateParams
) -> Quad:
    height, width = shape[:2]
    fraction = area / (width * height)
    if fraction < params.min_area:
        raise _not_found(
            f"no outline covers {params.min_area:.0%} of the image (largest {fraction:.1%}); "
            "lower edge_threshold if the tray barely differs from the table.",
            "too_small",
            area_fraction=round(fraction, 4),
        )
    x, y, w, h = cv2.boundingRect(contour)
    if (
        x <= _BORDER_MARGIN
        or y <= _BORDER_MARGIN
        or x + w >= width - _BORDER_MARGIN
        or y + h >= height - _BORDER_MARGIN
    ):
        raise _not_found(
            "the outline touches the image border (the tray is cut off, or something "
            "connects it to the edge).",
            "border",
        )
    if fraction > params.max_area:
        raise _not_found(
            f"the outline covers {fraction:.1%} of the image, above max_area.",
            "too_large",
            area_fraction=round(fraction, 4),
        )
    corners = _fit_sides(contour.reshape(-1, 2).astype(np.float64))
    if corners is None:
        raise _not_found(
            "the outline is not rectangular (no four straight sides).", "not_rectangular"
        )
    # The hull also covers anything stuck to the outside of the tray, so the area check
    # tolerates small attachments while rejecting outlines that are not a quadrilateral.
    shape_error = abs(float(cv2.contourArea(corners.astype(np.float32))) - area) / area
    if shape_error > params.max_shape_error:
        raise _not_found(
            "the outline is not rectangular.",
            "not_rectangular",
            shape_error=round(shape_error, 3),
        )
    _check_aspect(corners, params)
    return corners


def _check_aspect(corners: Quad, params: LocateParams) -> None:
    if params.aspect_ratio is None:
        return
    width, height = _side_lengths(corners)
    ratio = max(width, height) / max(min(width, height), 1e-9)
    if abs(ratio - params.aspect_ratio) > params.aspect_tolerance * params.aspect_ratio:
        raise _not_found(
            f"aspect ratio {ratio:.2f} differs from the expected {params.aspect_ratio}.",
            "aspect_ratio",
            aspect_ratio=round(ratio, 3),
        )


def _side_lengths(corners: Quad) -> tuple[float, float]:
    top_left, top_right, bottom_right, bottom_left = corners
    width = max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
    height = max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
    return float(width), float(height)


def _fit_sides(points: NDArray[np.float64]) -> Quad | None:
    """Corners where four straight sides meet, or None when the outline has no four sides.

    Each side is fitted to the outline points along its middle, so rounded corners do not
    pull the corners inwards, and points far off the line (something touching the tray
    from outside) are dropped before refitting.
    """
    box = cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32))).astype(np.float64)
    rough = _ordered(box)
    lines = []
    for index in range(4):
        line = _fit_side(points, rough[index], rough[(index + 1) % 4])
        if line is None:
            return None
        lines.append(line)
    corners = [_intersect(lines[(index - 1) % 4], lines[index]) for index in range(4)]
    if any(corner is None for corner in corners):
        return None
    return _ordered(np.array(corners, dtype=np.float64))


type _Line = tuple[NDArray[np.float64], NDArray[np.float64]]  # (point, unit direction)


def _fit_side(
    points: NDArray[np.float64], start: NDArray[np.float64], end: NDArray[np.float64]
) -> _Line | None:
    """The straight side near start->end, or None when that part of the outline is curved."""
    vector = end - start
    length = float(np.linalg.norm(vector))
    if length < 1:
        return None
    direction = vector / length
    normal = np.array([-direction[1], direction[0]])
    along = (points - start) @ direction / length
    across = np.abs((points - start) @ normal)
    side = points[
        (along > _CORNER_SKIP) & (along < 1 - _CORNER_SKIP) & (across < _SIDE_BAND * length)
    ]
    line: _Line | None = None
    for _ in range(_REFITS):
        if len(side) < _MIN_SIDE_POINTS:
            return None
        fitted = cv2.fitLine(side.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        line = (fitted[2:].astype(np.float64), fitted[:2].astype(np.float64))
        residual = _distance(side, line)
        keep = residual <= max(_MIN_TOLERANCE, 3 * float(np.median(residual)))
        if keep.all():
            break
        side = side[keep]
    else:
        if len(side) < _MIN_SIDE_POINTS:
            return None
        fitted = cv2.fitLine(side.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        line = (fitted[2:].astype(np.float64), fitted[:2].astype(np.float64))
    assert line is not None
    # A straight side has points on the line along most of its length; an arc (a round
    # outline) only near the point where the line touches it.
    on_line = side[_distance(side, line) <= max(_MIN_TOLERANCE, _LINE_TOLERANCE * length)]
    position = ((on_line - start) @ direction / length * _COVERAGE_BINS).astype(int)
    covered = len(np.unique(np.clip(position, 0, _COVERAGE_BINS - 1)))
    if covered < _MIN_COVERAGE * _COVERAGE_BINS * (1 - 2 * _CORNER_SKIP):
        return None
    return line


def _distance(points: NDArray[np.float64], line: _Line) -> NDArray[np.float64]:
    origin, unit = line
    return np.abs((points - origin) @ np.array([-unit[1], unit[0]]))


def _intersect(first: _Line, second: _Line) -> NDArray[np.float64] | None:
    (p, u), (q, v) = first, second
    det = u[0] * v[1] - u[1] * v[0]
    if abs(det) < 1e-6:
        return None
    t = ((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / det
    return p + t * u


def _ordered(quad: Quad) -> Quad:
    """Clockwise on screen from the top-left corner, long side on top (landscape output).

    The side highest in the image is the top among the sides that are clearly the long
    ones; when the sides differ by less than a few percent (a near-square tray, where
    noise decides which measures longer), among all four. A square tray rotated by
    exactly 45 degrees remains ambiguous.
    """
    centre = quad.mean(axis=0)
    clockwise = quad[np.argsort(np.arctan2(quad[:, 1] - centre[1], quad[:, 0] - centre[0]))]
    options = [np.roll(clockwise, -shift, axis=0) for shift in range(4)]

    def rank(option: Quad) -> tuple[bool, float, float]:
        top = float(np.linalg.norm(option[1] - option[0]))
        side = float(np.linalg.norm(option[2] - option[1]))
        top_y = float(option[0][1] + option[1][1]) / 2
        return (top < side * (1 - _SQUARE_TOLERANCE), top_y, float(option[0][0]))

    return min(options, key=rank)


def _rectify(frame: ImageFrame, corners: Quad, params: LocateParams, max_pixels: int) -> ImageFrame:
    width, height = _side_lengths(corners)
    if min(width, height) < 2:
        raise _not_found("the tray corners are degenerate.", "degenerate")
    inset_x, inset_y = width * params.inset, height * params.inset
    out_w = max(1, round(width - 2 * inset_x))
    out_h = max(1, round(height - 2 * inset_y))
    check_output_size("tray.locate", out_w, out_h, max_pixels)
    # The tray's corners land outside the output by the inset, so the rim is cut away.
    destination = np.array(
        [
            (-inset_x, -inset_y),
            (width - 1 - inset_x, -inset_y),
            (width - 1 - inset_x, height - 1 - inset_y),
            (-inset_x, height - 1 - inset_y),
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), destination)
    data = cv2.warpPerspective(
        frame.data, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return frame.derive(data, step=matrix.astype(np.float64))


def _mask_outside(
    frame: ImageFrame, rectified: ImageFrame, outline: NDArray[np.int32], inset: float
) -> ImageFrame:
    """Fill what lies outside the tray outline, shrunk by the inset, with the tray floor.

    The rectangular inset cannot cut the rim where the tray's corners are rounded; the
    rim's arcs would otherwise be segmented as parts.
    """
    inside = np.zeros((frame.height, frame.width), np.uint8)
    cv2.drawContours(inside, [outline], -1, 255, thickness=cv2.FILLED)
    width, height = rectified.width, rectified.height
    margin = inset / (1 - 2 * inset) * min(width, height) if inset > 0 else 0.0
    if margin > 0:
        distance = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
        inside = np.where(distance > margin, 255, 0).astype(np.uint8)
    warped = cv2.warpPerspective(
        inside,
        rectified.transform @ np.linalg.inv(frame.transform),
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    outside = warped == 0
    if not outside.any() or outside.all():
        return rectified
    data = np.array(rectified.data)
    data[outside] = np.median(data[~outside], axis=0).astype(np.uint8)
    return rectified.derive(data, step=np.eye(3))


OPERATIONS = (locate,)
