"""Geometric operations. Each records its coordinate transform on the output frame."""

import math
from enum import StrEnum
from typing import Annotated, Self

import cv2
import numpy as np
from pydantic import Field, model_validator

from vision_processing.errors import InputValidationError
from vision_processing.imaging import geometry
from vision_processing.imaging.decode import ImageLimits
from vision_processing.imaging.frame import ImageFrame
from vision_processing.operations.base import OperationParams, image_operation

CATEGORY = "transform"

# Output images may not exceed the default input limit, so parameters cannot be used to
# allocate arbitrary memory. M2 passes the configured limit through the pipeline context.
MAX_OUTPUT_PIXELS = ImageLimits().max_pixels


def _check_output_size(operation: str, width: int, height: int) -> None:
    if width * height > MAX_OUTPUT_PIXELS:
        raise InputValidationError(
            f"{operation} output would be too large.",
            details={"width": width, "height": height, "max_pixels": MAX_OUTPUT_PIXELS},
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
    interpolation: Interpolation = Interpolation.LINEAR

    @model_validator(mode="after")
    def _one_size_mode(self) -> Self:
        if (self.scale is None) == (self.width is None and self.height is None):
            raise ValueError("Give either 'scale', or 'width' and/or 'height'.")
        return self


@image_operation("image.resize", category=CATEGORY, params=ResizeParams)
def resize(frame: ImageFrame, params: ResizeParams) -> ImageFrame:
    """Resize by a factor, to an exact size, or to one side keeping the aspect ratio."""
    if params.scale is not None:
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

    _check_output_size("image.resize", width, height)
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


@image_operation("image.rotate", category=CATEGORY, params=RotateParams)
def rotate(frame: ImageFrame, params: RotateParams) -> ImageFrame:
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
    _check_output_size("image.rotate", width, height)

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


@image_operation("image.perspective", category=CATEGORY, params=PerspectiveParams)
def perspective(frame: ImageFrame, params: PerspectiveParams) -> ImageFrame:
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
    _check_output_size("image.perspective", width, height)
    dst = np.asarray(
        [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    data = cv2.warpPerspective(
        frame.data, matrix, (width, height), flags=params.interpolation.cv2_flag
    )
    return frame.derive(data, step=matrix.astype(np.float64))


OPERATIONS = (crop, resize, rotate, perspective)
