"""Image quality gate: reject images that cannot be measured reliably.

A wrong count that nobody notices costs more than a rejected image that is taken again,
so a pipeline can start with ``quality.check`` and stop with IMAGE_QUALITY instead.

The measurements depend on the scene as well as on the camera (a black conveyor lowers
the mean, a backlight saturates the background), so the defaults only reject clearly
unusable images; tighten them per product from images known to be good.
"""

from typing import Self

import cv2
import numpy as np
from pydantic import Field, model_validator

from vision_processing.errors import ImageQualityError
from vision_processing.imaging.frame import ColorSpace, ImageFrame
from vision_processing.operations.base import OperationParams, image_operation
from vision_processing.operations.preprocess import convert_color

_DARK, _BRIGHT = 2, 253  # grey levels counted as clipped (lost detail)


class QualityParams(OperationParams):
    min_brightness: float = Field(default=20, ge=0, le=255, description="Mean grey level.")
    max_brightness: float = Field(default=235, ge=0, le=255, description="Mean grey level.")
    min_contrast: float = Field(
        default=15,
        ge=0,
        le=255,
        description="Spread between the 1st and 99th percentile; low means a flat image "
        "(lens cap, no light, fog).",
    )
    max_clipped_dark: float = Field(
        default=0.6, ge=0, le=1, description="Fraction of black pixels (raise for a black belt)."
    )
    max_clipped_bright: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description="Fraction of saturated pixels (raise for a backlight around the tray).",
    )
    min_sharpness: float | None = Field(
        default=None,
        ge=0,
        description="Variance of the Laplacian. Depends on the scene and scale, so it is off "
        "by default; set it from images of the product known to be in focus.",
    )

    @model_validator(mode="after")
    def _range(self) -> Self:
        if self.min_brightness > self.max_brightness:
            raise ValueError("min_brightness must not exceed max_brightness")
        return self


@image_operation("quality.check", category="quality", params=QualityParams)
def check(frame: ImageFrame, params: QualityParams) -> ImageFrame:
    """Pass the image on unchanged, or stop with IMAGE_QUALITY and the measurements."""
    gray = np.asarray(convert_color(frame, ColorSpace.GRAY).data)
    # One histogram gives every grey-level statistic without sorting the pixels.
    histogram = np.bincount(gray.ravel(), minlength=256)
    share = histogram / gray.size
    cumulative = np.cumsum(share)
    low, high = np.searchsorted(cumulative, (0.01, 0.99))
    metrics = {
        "brightness": round(float(share @ np.arange(256)), 2),
        "contrast": float(high - low),
        "clipped_dark": round(float(share[: _DARK + 1].sum()), 4),
        "clipped_bright": round(float(share[_BRIGHT:].sum()), 4),
        "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
    }
    failed = [
        name
        for name, bad in (
            ("brightness_low", metrics["brightness"] < params.min_brightness),
            ("brightness_high", metrics["brightness"] > params.max_brightness),
            ("contrast_low", metrics["contrast"] < params.min_contrast),
            ("clipped_dark", metrics["clipped_dark"] > params.max_clipped_dark),
            ("clipped_bright", metrics["clipped_bright"] > params.max_clipped_bright),
            (
                "sharpness_low",
                params.min_sharpness is not None and metrics["sharpness"] < params.min_sharpness,
            ),
        )
        if bad
    ]
    if failed:
        raise ImageQualityError(
            f"Image quality too low to measure reliably: {', '.join(failed)}.",
            details={"failed": failed, "metrics": metrics},
        )
    return frame


OPERATIONS = (check,)
