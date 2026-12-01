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


# --- Regressions from the M6 review ---------------------------------------------------


def textured(seed: int = 3) -> np.ndarray:
    """Busy texture: alignment is easy, so only border handling can create differences."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, size=(200, 300), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 3)


@pytest.fixture
def texture_context(tmp_path: Path) -> ExecutionContext:
    cv2.imwrite(str(tmp_path / "texture.png"), textured())
    return ExecutionContext(references=ReferenceStore(tmp_path))


@pytest.mark.parametrize("shift", [0, 4, 8, 12])
def test_border_left_by_alignment_is_not_reported(
    texture_context: ExecutionContext, shift: int
) -> None:
    moved = misplaced(textured(), angle=0.0, shift=(shift, 0))

    found = diff(texture_context, moved, reference="texture.png", normalize_brightness=False)

    assert found.count == 0


def test_defect_boxes_stay_inside_the_image(context: ExecutionContext) -> None:
    found = diff(context, scratched(misplaced(golden(), shift=(8, 5))))

    assert found.count == 1
    box = found.objects[0].bbox
    assert box.x >= 0 and box.x + box.width <= 300 and box.y >= 0 and box.y + box.height <= 200


def test_many_differences_are_capped_but_counted(context: ExecutionContext) -> None:
    damaged = misplaced(golden())
    for x in range(70, 230, 12):
        for y in range(55, 145, 12):
            cv2.circle(damaged, (x, y), 3, 255, thickness=-1)

    found = diff(context, damaged, min_area=5, max_defects=10)

    assert found.count > 50
    assert len(found.objects) == 10
    areas = [obj.attributes["area_px"] for obj in found.objects]
    assert min(areas) >= 5


def test_hairline_scratch_needs_a_smaller_opening(context: ExecutionContext) -> None:
    # Pure pixel shift: no interpolation blur. With rotation, a 1 px line drops to about
    # half contrast and is indistinguishable from resampled edges (documented limit).
    thin = misplaced(golden(), angle=0.0, shift=(3, 2))
    cv2.line(thin, (170, 120), (220, 135), 250, 1)

    assert diff(context, thin, min_area=10).count == 0  # default open_size 3 erases it
    assert diff(context, thin, min_area=10, open_size=1, blur_size=1).count == 1


def test_a_different_part_is_rejected_instead_of_compared(context: ExecutionContext) -> None:
    other = np.full((200, 300), 60, dtype=np.uint8)
    cv2.circle(other, (60, 150), 40, 230, thickness=-1)
    cv2.rectangle(other, (180, 20), (290, 60), 140, thickness=-1)

    with pytest.raises(ImageError):
        diff(context, other)


def test_large_reference_is_aligned_coarse_to_fine(tmp_path: Path) -> None:
    large = cv2.resize(golden(), (1500, 1000), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(tmp_path / "large.png"), large)
    context = ExecutionContext(references=ReferenceStore(tmp_path))
    moved = misplaced(golden(), angle=1.5, shift=(6, -4))
    test = cv2.resize(scratched(moved), (1500, 1000), interpolation=cv2.INTER_CUBIC)

    found = diff(context, test, reference="large.png", min_area=200)

    assert found.count == 1
    assert found.objects[0].centroid == pytest.approx(
        (5 * SCRATCH_CENTRE[0], 5 * SCRATCH_CENTRE[1]), abs=15
    )
