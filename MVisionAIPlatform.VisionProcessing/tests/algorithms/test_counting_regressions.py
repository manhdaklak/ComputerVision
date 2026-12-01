"""Regression tests for counting issues found in the M3/M4 review."""

import math

import cv2
import numpy as np
import pytest
from synthetic import bgr_frame, gray_frame

from vision_processing.evaluation.metrics import iou
from vision_processing.objects import ObjectSet
from vision_processing.operations import counting, preprocess, segment, transform


def peaks(mask: np.ndarray, **params) -> ObjectSet:  # type: ignore[no-untyped-def]
    return counting.count_distance_peaks.execute(
        {"mask": gray_frame(mask)}, {"min_distance": 8, "min_area": 100, **params}
    )["objects"]


def blank() -> np.ndarray:
    return np.zeros((300, 300), dtype=np.uint8)


def ellipse(axes: tuple[int, int], angle: float) -> np.ndarray:
    mask = blank()
    cv2.ellipse(mask, (150, 150), axes, angle, 0, 360, 255, thickness=-1)
    return mask


def rotated_rectangle(size: tuple[int, int], angle: float) -> np.ndarray:
    mask = blank()
    corners = cv2.boxPoints(((150, 150), size, angle)).astype(np.int32)
    cv2.fillPoly(mask, [corners], 255)
    return mask


def washer() -> np.ndarray:
    mask = blank()
    cv2.circle(mask, (150, 150), 40, 255, thickness=-1)
    cv2.circle(mask, (150, 150), 25, 0, thickness=-1)
    return mask


def c_shape() -> np.ndarray:
    mask = blank()
    cv2.ellipse(mask, (150, 150), (50, 50), 0, 45, 315, 255, thickness=20)
    return mask


def l_shape() -> np.ndarray:
    mask = blank()
    mask[50:200, 50:80] = 255
    mask[170:200, 50:200] = 255
    return mask


@pytest.mark.parametrize(
    "mask",
    [
        ellipse((15, 12), 30),
        ellipse((30, 12), 15),
        ellipse((30, 12), 30),
        ellipse((30, 7), 45),
        rotated_rectangle((60, 20), 20),
        washer(),
        c_shape(),
        l_shape(),
    ],
    ids=[
        "ellipse-near-round",
        "ellipse-15deg",
        "ellipse-30deg",
        "thin-ellipse-45deg",
        "rectangle-20deg",
        "washer",
        "c-shape",
        "l-shape",
    ],  # fmt: skip
)
def test_single_objects_of_any_shape_or_angle_stay_whole(mask: np.ndarray) -> None:
    assert peaks(mask).count == 1


@pytest.mark.parametrize("spacing", [28, 29, 30])
def test_touching_chains_are_split(spacing: int) -> None:
    mask = blank()
    for index in range(4):
        cv2.circle(mask, (40 + index * spacing, 150), 15, 255, thickness=-1)

    assert peaks(mask).count == 4


def test_object_inside_a_hole_is_counted_separately() -> None:
    mask = washer()
    cv2.circle(mask, (150, 150), 12, 255, thickness=-1)  # a pin inside the washer

    contours = counting.count_contours.execute({"mask": gray_frame(mask)}, {})["objects"]

    assert contours.count == 2
    assert peaks(mask, min_area=50).count == 2
    pin = min(contours.objects, key=lambda obj: obj.area)
    assert pin.area == pytest.approx(math.pi * 12**2, rel=0.05)
    ring = max(contours.objects, key=lambda obj: obj.area)
    assert ring.area == pytest.approx(math.pi * (40**2 - 25**2), rel=0.05)  # hole excluded


def test_large_min_distance_is_accepted_and_keeps_one_seed() -> None:
    mask = np.zeros((600, 600), dtype=np.uint8)
    mask[20:580, 20:580] = 255

    assert peaks(mask, min_distance=1000).count == 1


# At scale s one mask pixel spans 1/s source pixels, so a box can be off by up to that
# much; the old pixel-centre boxes fell to IoU 0.44 at 0.25 and missed every match.
@pytest.mark.parametrize(("scale", "min_iou"), [(1.0, 0.99), (0.5, 0.85), (0.25, 0.7)])
def test_boxes_cover_whole_pixels_at_any_processing_scale(scale: float, min_iou: float) -> None:
    # Five 12x12 squares; a detector-style label is [x, y, 12, 12].
    image = np.zeros((200, 400), dtype=np.uint8)
    truth = [(20 + 70 * i, 80, 12, 12) for i in range(5)]
    for x, y, w, h in truth:
        image[y : y + h, x : x + w] = 255
    frame = gray_frame(image)
    if scale != 1.0:
        frame = transform.resize.execute(
            {"image": frame}, {"scale": scale, "interpolation": "area"}
        )["image"]
    mask = segment.threshold.execute({"image": frame}, {"method": "fixed", "value": 100})["image"]

    found = counting.count_contours.execute({"mask": mask}, {"min_area": 1})["objects"]

    boxes = [(o.bbox.x, o.bbox.y, o.bbox.width, o.bbox.height) for o in found.objects]
    assert len(boxes) == 5
    assert min(iou(t, b) for t, b in zip(truth, boxes, strict=True)) >= min_iou
    assert found.objects[0].area == pytest.approx(144, rel=0.1)


def test_area_estimate_ignores_specks_below_half_an_object() -> None:
    mask = np.zeros((300, 400), dtype=np.uint8)
    for x in (50, 120, 190):
        cv2.circle(mask, (x, 100), 15, 255, thickness=-1)
    for x in (50, 120, 190):
        cv2.circle(mask, (x, 220), 4, 255, thickness=-1)  # ~7 % of an object each

    found = counting.count_area_estimate.execute(
        {"mask": gray_frame(mask)}, {"unit_area": math.pi * 15**2, "min_area": 10}
    )["objects"]

    assert found.count == 3


def test_flatten_background_keeps_colour() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[:] = (40, 120, 200)

    flat = preprocess.flatten_background.execute({"image": bgr_frame(image)}, {"kernel_size": 31})[
        "image"
    ]

    assert np.abs(flat.data.astype(int) - (40, 120, 200)).max() <= 2


def test_flatten_background_does_not_blow_up_near_black_corners() -> None:
    # Vignetting: bright centre falling to almost black corners.
    ys, xs = np.indices((200, 200))
    radius = np.hypot(xs - 100, ys - 100)
    image = np.clip(160 * (1 - radius / 150) ** 2, 0, 255).astype(np.uint8)

    flat = preprocess.flatten_background.execute({"image": gray_frame(image)}, {"kernel_size": 31})[
        "image"
    ]

    # Corners that were black stay dark instead of being amplified into foreground.
    assert flat.data[:10, :10].mean() < 60
