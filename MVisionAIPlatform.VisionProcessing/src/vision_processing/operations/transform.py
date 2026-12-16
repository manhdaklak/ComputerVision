"""Geometric operations. Each records its coordinate transform on the output frame."""

import functools
import math
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Annotated, Any, Self

import cv2
import numpy as np
from pydantic import Field, model_validator

from vision_processing.errors import InputValidationError
from vision_processing.imaging import geometry
from vision_processing.imaging.frame import ImageFrame
from vision_processing.operations.base import (
    ExecutionContext,
    OperationParams,
    OperationSpec,
    Port,
    PortKind,
    image_operation,
    operation,
)

CATEGORY = "transform"
_IMAGE = Port("image", PortKind.IMAGE)


def _sized_operation[P: OperationParams](
    name: str, params: type[P]
) -> Callable[[Callable[[ImageFrame, P, int], ImageFrame]], OperationSpec]:
    """Like image_operation, but the function also gets the output pixel limit."""

    def decorate(fn: Callable[[ImageFrame, P, int], ImageFrame]) -> OperationSpec:
        @functools.wraps(fn)
        def run(inputs: Mapping[str, Any], parsed: P, context: ExecutionContext) -> dict[str, Any]:
            return {"image": fn(inputs["image"], parsed, context.max_output_pixels)}

        return operation(
            name, category=CATEGORY, params=params, inputs=(_IMAGE,), outputs=(_IMAGE,)
        )(run)

    return decorate


def check_output_size(operation: str, width: int, height: int, max_pixels: int) -> None:
    if width * height > max_pixels:
        raise InputValidationError(
            f"{operation} output would be too large.",
            details={"width": width, "height": height, "max_pixels": max_pixels},
        )


class Interpolation(StrEnum):
    NEAREST = "nearest"
    LINEAR = "linear"
    AREA = "area"
    CUBIC = "cubic"

    @property
    def cv2_flag(self) -> int:
        return {
            Interpolation.NEAREST: cv2.INTER_NEAREST,
            Interpolation.LINEAR: cv2.INTER_LINEAR,
            Interpolation.AREA: cv2.INTER_AREA,
            Interpolation.CUBIC: cv2.INTER_CUBIC,
        }[self]


class CropParams(OperationParams):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


@image_operation("image.crop", category=CATEGORY, params=CropParams)
def crop(frame: ImageFrame, params: CropParams) -> ImageFrame:
    """Cut a rectangular region of interest; it must lie inside the image."""
    if params.x + params.width > frame.width or params.y + params.height > frame.height:
        raise InputValidationError(
            "Crop region lies outside the image.",
            details={
                "region": params.model_dump(),
                "image": {"width": frame.width, "height": frame.height},
            },
        )
    region = frame.data[params.y : params.y + params.height, params.x : params.x + params.width]
    return frame.derive(region.copy(), step=geometry.translation(-params.x, -params.y))


class ResizeParams(OperationParams):
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    scale: float | None = Field(default=None, gt=0, le=16)
    max_side: int | None = Field(
        default=None,
        gt=0,
        description="Shrink, keeping the aspect ratio, so the longer side is at most this; "
        "never enlarges. Bounds the work per image whatever the camera resolution.",
    )
    interpolation: Interpolation = Interpolation.LINEAR

    @model_validator(mode="after")
    def _one_size_mode(self) -> Self:
        modes = (
            self.scale is not None,
            self.width is not None or self.height is not None,
            self.max_side is not None,
        )
        if sum(modes) != 1:
            raise ValueError("Give exactly one of 'scale', 'width'/'height' or 'max_side'.")
        return self


@_sized_operation("image.resize", ResizeParams)
def resize(frame: ImageFrame, params: ResizeParams, max_pixels: int) -> ImageFrame:
    """Resize by a factor, to an exact size, to one side, or down to a longest side."""
    if params.max_side is not None:
        factor = params.max_side / max(frame.width, frame.height)
        if factor >= 1:
            return frame
        width = max(1, round(frame.width * factor))
        height = max(1, round(frame.height * factor))
    elif params.scale is not None:
        width = max(1, round(frame.width * params.scale))
        height = max(1, round(frame.height * params.scale))
    elif params.width is not None and params.height is not None:
        width, height = params.width, params.height
    elif params.width is not None:
        width = params.width
        height = max(1, round(frame.height * params.width / frame.width))
    else:
        assert params.height is not None
        height = params.height
        width = max(1, round(frame.width * params.height / frame.height))

    check_output_size("image.resize", width, height, max_pixels)
    # Plain INTER_NEAREST samples floor(x / s) and ignores pixel centres, which would not
    # match geometry.scaling; the EXACT variant is centre-aligned.
    flag = (
        cv2.INTER_NEAREST_EXACT
        if params.interpolation is Interpolation.NEAREST
        else params.interpolation.cv2_flag
    )
    data = cv2.resize(frame.data, (width, height), interpolation=flag)
    step = geometry.scaling(width / frame.width, height / frame.height)
    return frame.derive(data, step=step)


class RotateParams(OperationParams):
    angle: float = Field(ge=-360, le=360, description="Degrees, counter-clockwise.")
    expand: bool = Field(
        default=True, description="Enlarge the canvas so no part of the image is cut off."
    )
    fill: Annotated[int, Field(ge=0, le=255)] = 0
    interpolation: Interpolation = Interpolation.LINEAR


@_sized_operation("image.rotate", RotateParams)
def rotate(frame: ImageFrame, params: RotateParams, max_pixels: int) -> ImageFrame:
    """Rotate about the image centre."""
    center = ((frame.width - 1) / 2, (frame.height - 1) / 2)
    affine = cv2.getRotationMatrix2D(center, params.angle, 1.0)
    width, height = frame.width, frame.height
    if params.expand:
        radians = math.radians(params.angle)
        cos, sin = abs(math.cos(radians)), abs(math.sin(radians))
        # Rounded before ceil so 90-degree turns do not gain a pixel from float error.
        width = math.ceil(round(frame.width * cos + frame.height * sin, 6))
        height = math.ceil(round(frame.width * sin + frame.height * cos, 6))
        affine[0, 2] += (width - 1) / 2 - center[0]
        affine[1, 2] += (height - 1) / 2 - center[1]
    check_output_size("image.rotate", width, height, max_pixels)

    data = cv2.warpAffine(
        frame.data,
        affine,
        (width, height),
        flags=params.interpolation.cv2_flag,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(params.fill,) * frame.channels,
    )
    return frame.derive(data, step=geometry.from_affine(affine))


type Point = tuple[float, float]


class PerspectiveParams(OperationParams):
    points: tuple[Point, Point, Point, Point] = Field(
        description="Source corners: top-left, top-right, bottom-right, bottom-left."
    )
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    interpolation: Interpolation = Interpolation.LINEAR


@_sized_operation("image.perspective", PerspectiveParams)
def perspective(frame: ImageFrame, params: PerspectiveParams, max_pixels: int) -> ImageFrame:
    """Warp a quadrilateral to an upright rectangle (e.g. a tray seen at an angle).

    Without an explicit size, the output uses the longer of each pair of opposite edges.
    """
    src = np.asarray(params.points, dtype=np.float32)
    if abs(cv2.contourArea(src)) < 1.0:
        raise InputValidationError("Perspective points must form a non-degenerate quadrilateral.")
    top, right, bottom, left = (
        np.linalg.norm(src[1] - src[0]),
        np.linalg.norm(src[2] - src[1]),
        np.linalg.norm(src[2] - src[3]),
        np.linalg.norm(src[3] - src[0]),
    )
    width = params.width or max(1, round(max(top, bottom)) + 1)
    height = params.height or max(1, round(max(left, right)) + 1)
    check_output_size("image.perspective", width, height, max_pixels)
    dst = np.asarray(
        [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    data = cv2.warpPerspective(
        frame.data, matrix, (width, height), flags=params.interpolation.cv2_flag
    )
    return frame.derive(data, step=matrix.astype(np.float64))


OPERATIONS = (crop, resize, rotate, perspective)
