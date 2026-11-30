"""Binarisation and morphology. Outputs are gray frames holding 0/255 masks."""

from enum import StrEnum

import cv2
from pydantic import Field

from vision_processing.imaging.frame import ImageFrame
from vision_processing.operations.base import OperationParams, image_operation
from vision_processing.operations.preprocess import OddInt, require_gray_or_bgr, to_gray

CATEGORY = "segmentation"


class ThresholdMethod(StrEnum):
    FIXED = "fixed"
    OTSU = "otsu"
    TRIANGLE = "triangle"
    ADAPTIVE_MEAN = "adaptive_mean"
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"


class ThresholdParams(OperationParams):
    method: ThresholdMethod = ThresholdMethod.OTSU
    value: int = Field(default=127, ge=0, le=255, description="Used by 'fixed' only.")
    invert: bool = Field(default=False, description="Mark dark pixels as foreground.")
    block_size: OddInt = Field(default=31, ge=3, le=255, description="Adaptive neighbourhood.")
    offset: float = Field(default=5.0, description="Adaptive: subtracted from the local mean.")


@image_operation("segment.threshold", category=CATEGORY, params=ThresholdParams)
def threshold(frame: ImageFrame, params: ThresholdParams) -> ImageFrame:
    """Binarise to a 0/255 mask; colour input is converted to gray first.

    Adaptive methods cope with uneven lighting; Otsu/triangle pick one global level.
    """
    gray = to_gray(frame)
    kind = cv2.THRESH_BINARY_INV if params.invert else cv2.THRESH_BINARY
    match params.method:
        case ThresholdMethod.FIXED:
            _, mask = cv2.threshold(gray.data, params.value, 255, kind)
        case ThresholdMethod.OTSU:
            _, mask = cv2.threshold(gray.data, 0, 255, kind | cv2.THRESH_OTSU)
        case ThresholdMethod.TRIANGLE:
            _, mask = cv2.threshold(gray.data, 0, 255, kind | cv2.THRESH_TRIANGLE)
        case ThresholdMethod.ADAPTIVE_MEAN | ThresholdMethod.ADAPTIVE_GAUSSIAN:
            adaptive = (
                cv2.ADAPTIVE_THRESH_MEAN_C
                if params.method is ThresholdMethod.ADAPTIVE_MEAN
                else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
            )
            mask = cv2.adaptiveThreshold(
                gray.data, 255, adaptive, kind, params.block_size, params.offset
            )
    return gray.derive(mask)


class MorphOperation(StrEnum):
    ERODE = "erode"
    DILATE = "dilate"
    OPEN = "open"
    CLOSE = "close"
    GRADIENT = "gradient"
    TOPHAT = "tophat"
    BLACKHAT = "blackhat"


class KernelShape(StrEnum):
    RECT = "rect"
    ELLIPSE = "ellipse"
    CROSS = "cross"


_MORPH_FLAGS = {
    MorphOperation.ERODE: cv2.MORPH_ERODE,
    MorphOperation.DILATE: cv2.MORPH_DILATE,
    MorphOperation.OPEN: cv2.MORPH_OPEN,
    MorphOperation.CLOSE: cv2.MORPH_CLOSE,
    MorphOperation.GRADIENT: cv2.MORPH_GRADIENT,
    MorphOperation.TOPHAT: cv2.MORPH_TOPHAT,
    MorphOperation.BLACKHAT: cv2.MORPH_BLACKHAT,
}
_KERNEL_FLAGS = {
    KernelShape.RECT: cv2.MORPH_RECT,
    KernelShape.ELLIPSE: cv2.MORPH_ELLIPSE,
    KernelShape.CROSS: cv2.MORPH_CROSS,
}


class MorphologyParams(OperationParams):
    operation: MorphOperation
    kernel_shape: KernelShape = KernelShape.ELLIPSE
    kernel_size: OddInt = Field(default=3, ge=1, le=99)
    iterations: int = Field(default=1, ge=1, le=20)


@image_operation("morph.apply", category=CATEGORY, params=MorphologyParams)
def morphology(frame: ImageFrame, params: MorphologyParams) -> ImageFrame:
    """Erode/dilate/open/close etc. Open removes specks, close fills small holes."""
    require_gray_or_bgr(frame, "morph.apply")
    kernel = cv2.getStructuringElement(
        _KERNEL_FLAGS[params.kernel_shape], (params.kernel_size, params.kernel_size)
    )
    data = cv2.morphologyEx(
        frame.data, _MORPH_FLAGS[params.operation], kernel, iterations=params.iterations
    )
    return frame.derive(data)


OPERATIONS = (threshold, morphology)
