"""Trays with pockets: report whether each pocket is empty, filled or overfilled.

Runs on a mask of the rectified tray (``tray.locate`` then thresholding), so the grid is
declared once per tray type, in fractions of the rectified tray image, and holds however
the tray lies under the camera. ``tray.locate`` outputs the tray in landscape with its
upper side on top: declare ``rows`` and ``cols`` as the tray looks that way round. The
tray must lie the same way round under the camera every time: turned by 180 degrees (or a
near-square tray by 90) its rows and columns come out swapped or reversed.
"""

from typing import Annotated, Self

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from vision_processing.errors import InputValidationError
from vision_processing.imaging.frame import ImageFrame
from vision_processing.objects import DetectedObject, ObjectSet, object_from_outline
from vision_processing.operations.base import OperationParams, mask_to_objects_operation

POCKET = "pocket"
EMPTY, FILLED, OVERFILLED, FRAGMENTS = "empty", "filled", "overfilled", "fragments"
_MIN_POCKET_PIXELS = 8  # a pocket narrower than this in the mask cannot be measured

Fraction = Annotated[float, Field(ge=0, le=1)]


class PocketParams(OperationParams):
    rows: int = Field(ge=1, le=100)
    cols: int = Field(ge=1, le=100)
    area: list[Fraction] = Field(
        default_factory=lambda: [0.0, 0.0, 1.0, 1.0],
        min_length=4,
        max_length=4,
        description="Grid extent [x0, y0, x1, y1] as fractions of the rectified tray image: "
        "the outer edges of the outermost pockets.",
    )
    pocket_size: float = Field(
        default=0.8,
        gt=0,
        le=1,
        description="Share of each grid cell measured as the pocket; below 1 keeps the walls "
        "between pockets, and parts of the neighbours, out of the measurement.",
    )
    min_fill: float = Field(
        default=0.1,
        gt=0,
        le=1,
        description="Foreground fraction from which a pocket is not empty.",
    )
    max_fill: Fraction | None = Field(
        default=None, description="Foreground fraction above which a pocket is overfilled."
    )
    max_parts: int = Field(default=1, ge=1, le=100, description="Separate parts a pocket may hold.")
    min_part_area: float = Field(
        default=0.05,
        gt=0,
        le=1,
        description="Share of the pocket a blob must cover to count as a part; smaller "
        "blobs (specks, fragments of a neighbour) only add to the fill.",
    )

    @model_validator(mode="after")
    def _ranges(self) -> Self:
        x0, y0, x1, y1 = self.area
        if x0 >= x1 or y0 >= y1:
            raise ValueError("area must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
        if self.max_fill is not None and self.min_fill > self.max_fill:
            raise ValueError("min_fill must not exceed max_fill")
        return self


@mask_to_objects_operation("tray.pockets", category="tray", params=PocketParams)
def pockets(mask: ImageFrame, params: PocketParams) -> ObjectSet:
    """Report every pocket of a grid, row by row, labelled empty, filled or overfilled.

    A pocket with foreground but no blob of at least ``min_part_area`` is ``fragments``:
    a broken part, or pieces of a neighbour's part reaching over the wall. Each pocket
    carries ``row``, ``col``, ``fill`` (foreground fraction) and ``parts`` (blobs of at
    least ``min_part_area``). The count is the number of filled and overfilled pockets,
    not the number of parts.
    """
    binary = (np.asarray(mask.data) > 0).astype(np.uint8)
    results: list[DetectedObject] = []
    for row in range(params.rows):
        for col in range(params.cols):
            left, top, right, bottom = _pocket_box(mask, params, row, col)
            window = binary[top:bottom, left:right]
            fill = float(window.mean())
            parts = _count_parts(window, params.min_part_area)
            corners = np.array(
                [(left, top), (right, top), (right, bottom), (left, bottom)], dtype=np.float64
            )
            results.append(
                object_from_outline(
                    corners,
                    mask,
                    label=_state(fill, parts, params),
                    kind=POCKET,
                    edges=True,
                    attributes={"row": row, "col": col, "fill": round(fill, 4), "parts": parts},
                )
            )
    count = sum(pocket.label in (FILLED, OVERFILLED) for pocket in results)
    return ObjectSet(tuple(results), count, "tray.pockets@1", POCKET)


def _pocket_box(
    mask: ImageFrame, params: PocketParams, row: int, col: int
) -> tuple[int, int, int, int]:
    """Pixel edges (left, top, right, bottom) of one pocket in the mask."""
    x0, y0, x1, y1 = params.area
    cell_w = (x1 - x0) * mask.width / params.cols
    cell_h = (y1 - y0) * mask.height / params.rows
    margin = (1 - params.pocket_size) / 2
    left = round(x0 * mask.width + (col + margin) * cell_w)
    right = round(x0 * mask.width + (col + 1 - margin) * cell_w)
    top = round(y0 * mask.height + (row + margin) * cell_h)
    bottom = round(y0 * mask.height + (row + 1 - margin) * cell_h)
    if min(right - left, bottom - top) < _MIN_POCKET_PIXELS:
        raise InputValidationError(
            f"The pocket grid is too fine for a {mask.width}x{mask.height} tray image.",
            details={"rows": params.rows, "cols": params.cols, "area": params.area},
        )
    return left, top, right, bottom


def _count_parts(window: NDArray[np.uint8], min_part_area: float) -> int:
    _, _, stats, _ = cv2.connectedComponentsWithStats(window, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]  # label 0 is the background
    return int(np.count_nonzero(areas >= min_part_area * window.size))


def _state(fill: float, parts: int, params: PocketParams) -> str:
    if fill < params.min_fill:
        return EMPTY
    if parts == 0:
        return FRAGMENTS
    if parts > params.max_parts or (params.max_fill is not None and fill > params.max_fill):
        return OVERFILLED
    return FILLED


OPERATIONS = (pockets,)
