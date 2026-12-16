"""Pixel-level preprocessing: colour conversion, filtering and enhancement.

None of these change geometry, so the frame transform is carried over unchanged.
"""

from enum import StrEnum
from typing import Annotated

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import AfterValidator, Field

from vision_processing.errors import InputValidationError
from vision_processing.imaging.frame import ColorSpace, ImageFrame
from vision_processing.operations.base import OperationParams, image_operation

_CONVERSIONS: dict[tuple[ColorSpace, ColorSpace], int] = {
    (ColorSpace.BGR, ColorSpace.GRAY): cv2.COLOR_BGR2GRAY,
    (ColorSpace.GRAY, ColorSpace.BGR): cv2.COLOR_GRAY2BGR,
    (ColorSpace.BGR, ColorSpace.HSV): cv2.COLOR_BGR2HSV,
    (ColorSpace.HSV, ColorSpace.BGR): cv2.COLOR_HSV2BGR,
    (ColorSpace.BGR, ColorSpace.LAB): cv2.COLOR_BGR2LAB,
    (ColorSpace.LAB, ColorSpace.BGR): cv2.COLOR_LAB2BGR,
}


def convert_color(frame: ImageFrame, target: ColorSpace) -> ImageFrame:
    """Convert between colour spaces, going through BGR when there is no direct conversion."""
    if frame.color is target:
        return frame
    direct = _CONVERSIONS.get((frame.color, target))
    if direct is not None:
        return frame.derive(cv2.cvtColor(frame.data, direct), color=target)
    return convert_color(convert_color(frame, ColorSpace.BGR), target)


def to_gray(frame: ImageFrame) -> ImageFrame:
    return convert_color(frame, ColorSpace.GRAY)


def require_gray_or_bgr(frame: ImageFrame, operation: str) -> None:
    if frame.color not in (ColorSpace.GRAY, ColorSpace.BGR):
        raise InputValidationError(
            f"{operation} needs a gray or BGR image, got {frame.color}.",
            details={"operation": operation, "color": str(frame.color)},
        )


def _odd(value: int) -> int:
    if value % 2 == 0:
        raise ValueError("must be odd")
    return value


OddInt = Annotated[int, AfterValidator(_odd)]


class ConvertColorParams(OperationParams):
    to: ColorSpace


@image_operation("color.convert", category="preprocess", params=ConvertColorParams)
def color_convert(frame: ImageFrame, params: ConvertColorParams) -> ImageFrame:
    """Convert to gray, BGR, HSV or LAB."""
    return convert_color(frame, params.to)


class BlurMethod(StrEnum):
    GAUSSIAN = "gaussian"
    MEDIAN = "median"
    BOX = "box"


class BlurParams(OperationParams):
    method: BlurMethod = BlurMethod.GAUSSIAN
    kernel_size: OddInt = Field(default=5, ge=1, le=99)


@image_operation("filter.blur", category="preprocess", params=BlurParams)
def blur(frame: ImageFrame, params: BlurParams) -> ImageFrame:
    """Smooth the image. Median removes salt-and-pepper noise while keeping edges."""
    require_gray_or_bgr(frame, "filter.blur")
    size = params.kernel_size
    match params.method:
        case BlurMethod.GAUSSIAN:
            data = cv2.GaussianBlur(frame.data, (size, size), 0)
        case BlurMethod.MEDIAN:
            data = cv2.medianBlur(frame.data, size)
        case BlurMethod.BOX:
            data = cv2.blur(frame.data, (size, size))
    return frame.derive(data)


class DenoiseMethod(StrEnum):
    NL_MEANS = "nl_means"
    BILATERAL = "bilateral"


class DenoiseParams(OperationParams):
    method: DenoiseMethod = DenoiseMethod.NL_MEANS
    strength: float = Field(
        default=10.0, gt=0, le=100, description="NL-means h, or bilateral sigma."
    )


@image_operation("filter.denoise", category="preprocess", params=DenoiseParams)
def denoise(frame: ImageFrame, params: DenoiseParams) -> ImageFrame:
    """Edge-preserving noise reduction. NL-means is stronger but much slower."""
    require_gray_or_bgr(frame, "filter.denoise")
    if params.method is DenoiseMethod.BILATERAL:
        data = cv2.bilateralFilter(frame.data, 9, params.strength, params.strength)
    elif frame.color is ColorSpace.GRAY:
        data = cv2.fastNlMeansDenoising(frame.data, None, params.strength)
    else:
        data = cv2.fastNlMeansDenoisingColored(frame.data, None, params.strength, params.strength)
    return frame.derive(data)


class SharpenParams(OperationParams):
    sigma: float = Field(default=1.5, gt=0, le=20)
    amount: float = Field(default=1.0, gt=0, le=5)


@image_operation("filter.sharpen", category="preprocess", params=SharpenParams)
def sharpen(frame: ImageFrame, params: SharpenParams) -> ImageFrame:
    """Unsharp mask: original + amount * (original - gaussian blur)."""
    require_gray_or_bgr(frame, "filter.sharpen")
    blurred = cv2.GaussianBlur(frame.data, (0, 0), params.sigma)
    data = cv2.addWeighted(frame.data, 1 + params.amount, blurred, -params.amount, 0)
    return frame.derive(data)


class ClaheParams(OperationParams):
    clip_limit: float = Field(default=2.0, gt=0, le=40)
    tile_grid: int = Field(default=8, ge=1, le=64)


@image_operation("enhance.clahe", category="preprocess", params=ClaheParams)
def clahe(frame: ImageFrame, params: ClaheParams) -> ImageFrame:
    """Local contrast equalisation; colour images are equalised on LAB lightness only."""
    require_gray_or_bgr(frame, "enhance.clahe")
    equalizer = cv2.createCLAHE(
        clipLimit=params.clip_limit, tileGridSize=(params.tile_grid, params.tile_grid)
    )
    if frame.color is ColorSpace.GRAY:
        return frame.derive(equalizer.apply(frame.data))
    lab = cv2.cvtColor(frame.data, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = equalizer.apply(lab[:, :, 0])
    return frame.derive(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))


class ObjectPolarity(StrEnum):
    BRIGHT = "bright"
    DARK = "dark"
    ANY = "any"


class FlattenBackgroundParams(OperationParams):
    objects: ObjectPolarity = Field(
        default=ObjectPolarity.BRIGHT,
        description="Whether objects are brighter or darker than the background. 'any': "
        "they may be either (shiny metal with dark shadows); the output is then each "
        "pixel's distance from the background, so objects always come out bright.",
    )
    kernel_size: OddInt = Field(
        default=51,
        ge=3,
        le=501,
        description="'bright'/'dark': must exceed the largest object's diameter. 'any': "
        "objects need only be thinner than half of it, so long parts may be longer.",
    )


@image_operation(
    "enhance.flatten_background", category="preprocess", params=FlattenBackgroundParams
)
def flatten_background(frame: ImageFrame, params: FlattenBackgroundParams) -> ImageFrame:
    """Remove uneven lighting so a single global threshold works afterwards.

    'bright'/'dark': divide by a background estimate (flat-field correction), the image
    with objects morphologically erased (opening for bright objects, closing for dark).
    'any': the background is a median, which erases both polarities; the output is the
    absolute difference from it, so every object comes out bright on a dark background.
    """
    require_gray_or_bgr(frame, "enhance.flatten_background")
    background = _estimate_background(frame.data, params)
    image = frame.data.astype(np.float32)
    if params.objects is ObjectPolarity.ANY:
        deviation = np.abs(image - background)
        return frame.derive(np.clip(deviation + 0.5, 0, 255).astype(np.uint8))
    # Per channel, so colour survives; the floor keeps near-black areas (vignetted
    # corners) from being amplified into bright noise.
    level = background.reshape(-1, frame.channels).mean(axis=0)
    floor = np.maximum(0.2 * level, 1.0)
    flattened = image * (level / np.maximum(background, floor))
    return frame.derive(np.clip(flattened + 0.5, 0, 255).astype(np.uint8))


def _estimate_background(
    data: NDArray[np.uint8], params: FlattenBackgroundParams
) -> NDArray[np.float32]:
    # Large kernels are slow at full resolution; the background is smooth, so it is
    # estimated on a reduced image and scaled back.
    factor = max(1, params.kernel_size // 16)
    height, width = data.shape[:2]
    small = cv2.resize(
        data,
        (max(1, width // factor), max(1, height // factor)),
        interpolation=cv2.INTER_AREA,
    )
    size = max(3, (params.kernel_size // factor) | 1)
    if params.objects is ObjectPolarity.ANY:
        # A median erases objects of either polarity as long as they fill less than half
        # the window, so long thin parts (bolts) need only be thinner than the kernel.
        background = cv2.medianBlur(small, size)
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        operation = cv2.MORPH_OPEN if params.objects is ObjectPolarity.BRIGHT else cv2.MORPH_CLOSE
        background = cv2.morphologyEx(small, operation, kernel)
    background = cv2.GaussianBlur(background, (size, size), 0)
    return cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR).astype(
        np.float32
    )


OPERATIONS = (color_convert, blur, denoise, sharpen, clahe, flatten_background)
