import numpy as np
import pytest
from synthetic import bgr_frame, discs_image, gray_frame, iou

from vision_processing.imaging import ColorSpace, ImageFrame
from vision_processing.operations import segment

CENTRES = [(30, 30), (90, 30), (150, 30), (30, 90), (90, 90), (150, 90)]


def run(spec, frame: ImageFrame, **params) -> ImageFrame:  # type: ignore[no-untyped-def]
    return spec.execute({"image": frame}, params)["image"]


@pytest.mark.parametrize("method", ["otsu", "triangle"])
def test_global_threshold_recovers_discs_on_flat_background(method: str) -> None:
    image, truth = discs_image(180, 120, CENTRES, radius=15)

    mask = run(segment.threshold, gray_frame(image), method=method)

    assert mask.color is ColorSpace.GRAY
    assert set(np.unique(mask.data)) <= {0, 255}
    assert np.array_equal(mask.data, truth)


def test_invert_marks_dark_objects() -> None:
    image, truth = discs_image(180, 120, CENTRES, radius=15, foreground=40, background=210)

    mask = run(segment.threshold, gray_frame(image), method="otsu", invert=True)

    assert np.array_equal(mask.data, truth)


def test_fixed_threshold_is_strictly_greater_than_value() -> None:
    data = np.array([[100, 101]], dtype=np.uint8)

    mask = run(segment.threshold, gray_frame(data), method="fixed", value=100)

    assert mask.data.tolist() == [[0, 255]]


def test_color_input_is_thresholded_on_gray() -> None:
    image, truth = discs_image(180, 120, CENTRES, radius=15)

    mask = run(segment.threshold, bgr_frame(np.dstack([image] * 3)), method="otsu")

    assert np.array_equal(mask.data, truth)


def test_adaptive_threshold_handles_uneven_lighting_where_otsu_fails() -> None:
    # Dark parts on a background lit from 40 (left) to 230 (right); every part is 60 levels
    # darker than the background around it, so no single global level separates them.
    width, height = 240, 120
    centres = [(30, 40), (90, 40), (150, 40), (210, 40), (60, 90), (180, 90)]
    background = np.tile(np.linspace(100, 230, width), (height, 1))
    _, truth = discs_image(width, height, centres, radius=12)
    image = np.clip(background - 60 * (truth > 0), 0, 255).astype(np.uint8)

    adaptive = run(
        segment.threshold,
        gray_frame(image),
        method="adaptive_gaussian",
        invert=True,
        block_size=51,
        offset=20,
    )
    otsu = run(segment.threshold, gray_frame(image), method="otsu", invert=True)

    assert iou(adaptive.data, truth) > 0.9
    assert iou(otsu.data, truth) < 0.5


def test_open_removes_specks_and_keeps_objects() -> None:
    _, truth = discs_image(180, 120, CENTRES, radius=15)
    noisy = truth.copy()
    noisy[5, 5] = noisy[110, 170] = 255

    result = run(segment.morphology, gray_frame(noisy), operation="open", kernel_size=3)

    assert result.data[5, 5] == 0 and result.data[110, 170] == 0
    assert iou(result.data, truth) > 0.97


def test_close_fills_small_holes() -> None:
    _, truth = discs_image(180, 120, CENTRES, radius=15)
    holed = truth.copy()
    holed[29:32, 29:32] = 0

    result = run(segment.morphology, gray_frame(holed), operation="close", kernel_size=5)

    assert np.all(result.data[29:32, 29:32] == 255)
