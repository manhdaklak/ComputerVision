from pathlib import Path

import cv2
import numpy as np
import pytest
from synthetic import gray_frame

from vision_processing.errors import ConfigurationError, ImageError, InputValidationError
from vision_processing.objects import ObjectSet
from vision_processing.operations.base import ExecutionContext
from vision_processing.operations.defects import rules, template_diff
from vision_processing.runtime.references import ReferenceStore

SCRATCH_CENTRE = (195.0, 127.5)  # midpoint of the line drawn from (170,120) to (220,135)


def golden() -> np.ndarray:
    """A textured part: plate, hole and printed marking, so alignment has something to use."""
    image = np.full((200, 300), 60, dtype=np.uint8)
    cv2.rectangle(image, (60, 50), (240, 150), 180, thickness=-1)
    cv2.circle(image, (150, 100), 25, 90, thickness=-1)
    cv2.putText(image, "AB12", (80, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 250, 2)
    return image


def misplaced(image: np.ndarray, angle: float = 1.0, shift: tuple[int, int] = (3, 2)) -> np.ndarray:
    matrix = cv2.getRotationMatrix2D((150, 100), angle, 1.0)
    matrix[:, 2] += shift
    return cv2.warpAffine(image, matrix, (300, 200), borderMode=cv2.BORDER_REPLICATE)


def scratched(image: np.ndarray) -> np.ndarray:
    damaged = image.copy()
    cv2.line(damaged, (170, 120), (220, 135), 250, 3)
    return damaged


@pytest.fixture
def context(tmp_path: Path) -> ExecutionContext:
    cv2.imwrite(str(tmp_path / "golden.png"), golden())
    return ExecutionContext(references=ReferenceStore(tmp_path))


def diff(context: ExecutionContext, image: np.ndarray, **params) -> ObjectSet:  # type: ignore[no-untyped-def]
    return template_diff.execute(
        {"image": gray_frame(image)}, {"reference": "golden.png", **params}, context
    )["defects"]


def test_good_part_has_no_defects_despite_misplacement(context: ExecutionContext) -> None:
    assert diff(context, misplaced(golden())).count == 0


def test_scratch_is_found_at_its_position(context: ExecutionContext) -> None:
    found = diff(context, scratched(misplaced(golden())))

    assert found.count == 1
    [defect] = found.objects
    assert defect.kind == "defect"
    assert defect.centroid == pytest.approx(SCRATCH_CENTRE, abs=3)
    assert defect.attributes["max_difference"] > 100


def test_without_alignment_misplacement_causes_false_defects(context: ExecutionContext) -> None:
    # Documents why alignment is on by default.
    assert diff(context, misplaced(golden()), align=False).count > 1


def test_brightness_change_is_tolerated_when_normalised(context: ExecutionContext) -> None:
    brighter = np.clip(misplaced(golden()).astype(int) + 50, 0, 255).astype(np.uint8)

    assert diff(context, brighter).count == 0
    assert diff(context, brighter, normalize_brightness=False).count > 0


def test_input_of_a_different_size_is_compared_on_the_reference_grid(
    context: ExecutionContext,
) -> None:
    larger = cv2.resize(scratched(misplaced(golden())), (600, 400), interpolation=cv2.INTER_CUBIC)

    found = diff(context, larger)

    assert found.count == 1
    # Reported in the coordinates of the image that was sent (twice the reference size).
    assert found.objects[0].centroid == pytest.approx(
        (2 * SCRATCH_CENTRE[0], 2 * SCRATCH_CENTRE[1]), abs=6
    )


def test_featureless_image_fails_alignment_clearly(context: ExecutionContext) -> None:
    with pytest.raises(ImageError, match="aligned"):
        diff(context, np.zeros((200, 300), dtype=np.uint8))


@pytest.mark.parametrize("name", ["../golden.png", "sub/golden.png", "missing.png", ".hidden"])
def test_reference_names_stay_inside_the_folder(context: ExecutionContext, name: str) -> None:
    with pytest.raises(InputValidationError):
        diff(context, golden(), reference=name)


def test_template_diff_needs_a_reference_store() -> None:
    with pytest.raises(ConfigurationError):
        diff(ExecutionContext(), golden())


def _mask_with_component() -> np.ndarray:
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:40, 20:60] = 255  # component in region "left"
    mask[60:62, 150:190] = 255  # a thin burr in region "keep_out"
    return mask


REGIONS = [
    {"name": "left", "x": 10, "y": 10, "width": 60, "height": 40, "min_fill": 0.2},
    {"name": "right", "x": 120, "y": 10, "width": 60, "height": 40, "min_fill": 0.2},
    {"name": "keep_out", "x": 140, "y": 55, "width": 55, "height": 40, "max_fill": 0.01},
]


def test_rules_report_missing_and_excess_material() -> None:
    found = rules.execute({"mask": gray_frame(_mask_with_component())}, {"regions": REGIONS})[
        "objects"
    ]

    reasons = {obj.label: obj.attributes["reason"] for obj in found.objects}
    assert reasons == {"right": "missing", "keep_out": "excess"}
    right = next(obj for obj in found.objects if obj.label == "right")
    assert (right.bbox.x, right.bbox.y, right.bbox.width, right.bbox.height) == (120, 10, 60, 40)
    assert right.attributes["fill"] == 0.0


def test_rule_regions_must_fit_the_mask() -> None:
    region = {"name": "big", "x": 0, "y": 0, "width": 500, "height": 10, "min_fill": 0.1}

    with pytest.raises(InputValidationError, match="outside"):
        rules.execute({"mask": gray_frame(_mask_with_component())}, {"regions": [region]})


def test_rule_fill_range_is_validated() -> None:
    region = {
        "name": "r",
        "x": 0,
        "y": 0,
        "width": 5,
        "height": 5,
        "min_fill": 0.8,
        "max_fill": 0.2,
    }

    with pytest.raises(InputValidationError):
        rules.parse_params({"regions": [region]})
