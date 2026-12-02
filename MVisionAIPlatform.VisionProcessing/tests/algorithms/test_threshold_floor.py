"""Thresholding with a floor on the distance from the background."""

import numpy as np
import pytest
from synthetic import discs_image, gray_frame

from vision_processing.operations import segment


@pytest.mark.parametrize("invert", [False, True])
def test_min_contrast_keeps_noise_out_of_an_empty_image(invert: bool) -> None:
    noise = np.random.default_rng(0).normal(100, 4, (120, 160)).clip(0, 255).astype(np.uint8)
    params = {"method": "otsu", "invert": invert}

    split = segment.threshold.execute({"image": gray_frame(noise)}, params)["image"].data
    assert (split > 0).mean() > 0.2  # Otsu alone cuts the noise in two
    empty = segment.threshold.execute({"image": gray_frame(noise)}, {**params, "min_contrast": 15})
    assert (empty["image"].data > 0).mean() < 0.01  # only the far tail of the noise


@pytest.mark.parametrize("method", ["otsu", "triangle"])
def test_min_contrast_does_not_change_a_clear_split(method: str) -> None:
    image, _ = discs_image(160, 120, [(40, 40), (110, 70)], radius=15)
    params = {"method": method}

    plain = segment.threshold.execute({"image": gray_frame(image)}, params)["image"].data
    floored = segment.threshold.execute(
        {"image": gray_frame(image)}, {**params, "min_contrast": 15}
    )["image"].data
    assert np.array_equal(plain, floored)


def test_min_contrast_keeps_objects_covering_most_of_the_image() -> None:
    # Parts on more than half the pixels: the median is a part level, not the background.
    centres = [(x, y) for x in range(20, 160, 30) for y in range(20, 120, 30)]
    image, _ = discs_image(160, 120, centres, radius=14, foreground=140, background=110)
    params = {"method": "otsu"}

    plain = segment.threshold.execute({"image": gray_frame(image)}, params)["image"].data
    floored = segment.threshold.execute(
        {"image": gray_frame(image)}, {**params, "min_contrast": 10}
    )["image"].data
    assert (plain > 0).mean() > 0.5
    assert np.array_equal(plain, floored)
