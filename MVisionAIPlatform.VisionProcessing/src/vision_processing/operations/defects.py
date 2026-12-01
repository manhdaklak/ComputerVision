"""Basic defect detection without training data.

- ``defect.rules``: each named region of a mask must be filled within a range, e.g. a
  component must be present (min_fill) or a zone must stay clear (max_fill);
- ``defect.template_diff``: compare with a golden reference image after aligning it, and
  report regions that differ.

Both output ``objects`` with ``kind="defect"``; the count is the number of defects. Whether
a part passes is a business decision taken by the caller from these results.
"""

from collections.abc import Mapping
from typing import Any, Self

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from vision_processing.errors import ConfigurationError, ImageError, InputValidationError
from vision_processing.imaging import geometry
from vision_processing.imaging.frame import ColorSpace, ImageFrame
from vision_processing.objects import DetectedObject, ObjectSet, object_from_outline, reading_order
from vision_processing.operations.base import (
    ExecutionContext,
    OperationParams,
    Port,
    PortKind,
    mask_to_objects_operation,
    operation,
)
from vision_processing.operations.preprocess import OddInt, convert_color

CATEGORY = "defect"
DEFECT = "defect"
_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"


class Region(OperationParams):
    name: str = Field(pattern=_NAME_PATTERN)
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    min_fill: float = Field(default=0, ge=0, le=1, description="Minimum foreground fraction.")
    max_fill: float = Field(default=1, ge=0, le=1, description="Maximum foreground fraction.")

    @model_validator(mode="after")
    def _range(self) -> Self:
        if self.min_fill > self.max_fill:
            raise ValueError("min_fill must not exceed max_fill")
        return self


class RulesParams(OperationParams):
    regions: list[Region] = Field(
        min_length=1, max_length=200, description="Regions in mask-frame pixels."
    )


@mask_to_objects_operation("defect.rules", category=CATEGORY, params=RulesParams)
def rules(mask: ImageFrame, params: RulesParams) -> ObjectSet:
    """Report each region whose foreground fraction lies outside [min_fill, max_fill]."""
    binary = np.asarray(mask.data) > 0
    defects: list[DetectedObject] = []
    for region in params.regions:
        if region.x + region.width > mask.width or region.y + region.height > mask.height:
            raise InputValidationError(
                f"Region '{region.name}' lies outside the mask.",
                details={"region": region.name},
            )
        window = binary[region.y : region.y + region.height, region.x : region.x + region.width]
        fill = float(window.mean())
        if region.min_fill <= fill <= region.max_fill:
            continue
        corners = np.array(
            [
                (region.x, region.y),
                (region.x + region.width, region.y),
                (region.x + region.width, region.y + region.height),
                (region.x, region.y + region.height),
            ],
            dtype=np.float64,
        )
        defects.append(
            object_from_outline(
                corners,
                mask,
                label=region.name,
                kind=DEFECT,
                edges=True,
                attributes={
                    "fill": round(fill, 4),
                    "min_fill": region.min_fill,
                    "max_fill": region.max_fill,
                    "reason": "missing" if fill < region.min_fill else "excess",
                },
            )
        )
    return ObjectSet(reading_order(defects), len(defects), "defect.rules@1", DEFECT)


class TemplateDiffParams(OperationParams):
    reference: str = Field(description="File name in the references folder.")
    align: bool = Field(
        default=True, description="Correct small shifts and rotations (ECC) before comparing."
    )
    min_alignment: float = Field(
        default=0.7,
        ge=0,
        le=1,
        description="Minimum ECC correlation after alignment; below it the image is rejected "
        "rather than compared against a wrongly aligned reference.",
    )
    normalize_brightness: bool = Field(
        default=True, description="Match mean and contrast to the reference first."
    )
    blur_size: OddInt = Field(default=5, ge=1, le=31, description="Suppresses pixel noise.")
    threshold: int = Field(default=40, ge=1, le=255, description="Grey-level difference.")
    open_size: OddInt = Field(
        default=3,
        ge=1,
        le=31,
        description="Opening removes differences thinner than this; 1 keeps hairline scratches.",
    )
    min_area: float = Field(
        default=30, ge=0, description="In reference-image pixels; smaller differences are ignored."
    )
    max_defects: int = Field(
        default=100,
        ge=1,
        le=10_000,
        description="Only the largest are returned as objects; the count still covers all.",
    )
    label: str = Field(default="difference", pattern=_NAME_PATTERN)


_IMAGE = Port("image", PortKind.IMAGE)
_DEFECTS = Port("defects", PortKind.OBJECTS)
_MAX_GAIN = 2.0  # brightness normalisation may at most double or halve contrast
_ECC_COARSE_SIDE = 640  # coarse alignment size; refinement then runs at full size


@operation(
    "defect.template_diff",
    category=CATEGORY,
    params=TemplateDiffParams,
    inputs=(_IMAGE,),
    outputs=(_DEFECTS,),
)
def template_diff(
    inputs: Mapping[str, Any], params: TemplateDiffParams, context: ExecutionContext
) -> dict[str, Any]:
    """Find regions that differ from a golden reference image.

    The input is aligned to the reference with ECC (rotation + shift), so it should already
    be cropped to roughly the same field of view. Only the area the aligned image really
    covers is compared. Works when parts are positioned repeatably and lighting is stable;
    for variable parts use anomaly detection instead. Differences only 1-2 px wide are
    lost when the part is rotated (resampling halves their contrast); image them at a
    higher resolution if such scratches matter.
    """
    if context.references is None:
        raise ConfigurationError("No reference store is configured for template comparison.")
    reference = context.references.gray(params.reference)
    frame: ImageFrame = inputs["image"]
    gray = convert_color(frame, ColorSpace.GRAY)

    # Bring the input onto the reference grid; the step keeps source coordinates traceable.
    ref_h, ref_w = reference.shape
    to_reference = geometry.scaling(ref_w / gray.width, ref_h / gray.height)
    shrinking = ref_w * ref_h < gray.width * gray.height
    image = cv2.resize(
        gray.data,
        (ref_w, ref_h),
        interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR,
    )
    valid = np.full((ref_h, ref_w), 255, dtype=np.uint8)
    if params.align:
        warp = _ecc_alignment(image, reference, params.min_alignment)
        image = cv2.warpAffine(
            image,
            warp[:2],
            (ref_w, ref_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        # Pixels the warp had to invent at the border are not part of the image; blurring
        # later spreads them inwards, hence the margin.
        valid = cv2.warpAffine(valid, warp[:2], (ref_w, ref_h), flags=cv2.INTER_NEAREST)
        margin = params.blur_size + 2
        valid = cv2.erode(
            valid,
            np.ones((margin, margin), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        to_reference = warp @ to_reference
    aligned = gray.derive(image, step=to_reference)

    if params.normalize_brightness:
        image = _match_brightness(image, reference, valid > 0)
    if params.blur_size > 1:
        size = (params.blur_size, params.blur_size)
        image = cv2.GaussianBlur(image, size, 0)
        reference = cv2.GaussianBlur(reference, size, 0)

    difference = cv2.absdiff(image, reference)
    _, changed = cv2.threshold(difference, params.threshold - 1, 255, cv2.THRESH_BINARY)
    changed &= valid
    if params.open_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.open_size, params.open_size))
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel)

    # One labelling pass; each region is then handled inside its own bounding box.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
    regions = [
        label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] >= params.min_area
    ]
    regions.sort(key=lambda label: -stats[label, cv2.CC_STAT_AREA])
    defects = []
    for label in regions[: params.max_defects]:
        x, y, w, h, area = (int(value) for value in stats[label])
        inside = labels[y : y + h, x : x + w] == label
        values = difference[y : y + h, x : x + w][inside]
        contours, _ = cv2.findContours(
            inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        outline = max(contours, key=cv2.contourArea) + np.array([x, y], dtype=np.int32)
        defects.append(
            object_from_outline(
                outline,
                aligned,
                label=params.label,
                kind=DEFECT,
                pixel_area=area,
                attributes={
                    "area_px": area,
                    "mean_difference": round(float(values.mean()), 2),
                    "max_difference": int(values.max()),
                },
            )
        )
    found = ObjectSet(reading_order(defects), len(regions), "defect.template_diff@1", DEFECT)
    return {"defects": found}


def _ecc_alignment(
    image: NDArray[np.uint8], reference: NDArray[np.uint8], min_alignment: float
) -> geometry.Matrix:
    """Euclidean warp mapping ``image`` onto ``reference`` (3x3), coarse to fine."""
    height, width = reference.shape
    factor = min(1.0, _ECC_COARSE_SIDE / max(height, width))
    warp = np.eye(2, 3, dtype=np.float32)
    if factor < 1.0:
        size = (max(1, round(width * factor)), max(1, round(height * factor)))
        warp, _ = _ecc(
            cv2.resize(reference, size, interpolation=cv2.INTER_AREA),
            cv2.resize(image, size, interpolation=cv2.INTER_AREA),
            warp,
            iterations=100,
        )
        warp[:, 2] /= factor  # rotation does not depend on scale; the shift does
    warp, correlation = _ecc(reference, image, warp, iterations=30 if factor < 1.0 else 100)
    if correlation < min_alignment:
        raise ImageError(
            f"The image matches the reference poorly after alignment (correlation "
            f"{correlation:.2f} < {min_alignment}); check that it shows the same part and view.",
            details={"correlation": round(correlation, 3), "min_alignment": min_alignment},
        )
    return np.linalg.inv(geometry.from_affine(warp))


def _ecc(
    reference: NDArray[np.uint8],
    image: NDArray[np.uint8],
    warp: NDArray[np.float32],
    *,
    iterations: int,
) -> tuple[NDArray[np.float32], float]:
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-5)
    try:
        # ECC estimates the warp from reference to image; the caller inverts it.
        correlation, warp = cv2.findTransformECC(
            reference.astype(np.float32),
            image.astype(np.float32),
            warp,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            None,
            5,
        )
    except cv2.error as exc:
        raise ImageError(
            "The image could not be aligned to the reference; check framing and lighting, "
            "or disable 'align'."
        ) from exc
    return warp, float(correlation)


def _match_brightness(
    image: NDArray[np.uint8], reference: NDArray[np.uint8], valid: NDArray[np.bool_]
) -> NDArray[np.uint8]:
    """Match mean and contrast over the valid area.

    The gain is clamped so a nearly flat image (e.g. a failed exposure) is not amplified
    into noise and a flood of false defects.
    """
    if not valid.any():
        return image
    mean, std = float(image[valid].mean()), float(image[valid].std())
    ref_mean, ref_std = float(reference[valid].mean()), float(reference[valid].std())
    gain = float(np.clip(ref_std / std, 1 / _MAX_GAIN, _MAX_GAIN)) if std > 0 else 1.0
    scaled = (image.astype(np.float32) - mean) * gain + ref_mean
    return np.clip(scaled + 0.5, 0, 255).astype(np.uint8)


OPERATIONS = (rules, template_diff)
