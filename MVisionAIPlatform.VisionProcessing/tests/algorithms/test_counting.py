"""Counting accuracy per scenario.

Each scenario states the true count. Where a method is known to fail on a scenario, the
test asserts that failure, so the limits stay documented and visible if behaviour changes.
"""

import math

import cv2
import numpy as np
import pytest
from synthetic import gray_frame

from vision_processing.errors import InputValidationError
from vision_processing.imaging import ColorSpace, ImageFrame
from vision_processing.objects import ObjectSet
from vision_processing.operations import counting, preprocess, segment, transform

RADIUS = 15


def discs_mask(
    centres: list[tuple[float, float]], size: tuple[int, int] = (300, 400)
) -> np.ndarray:
    mask = np.zeros(size, dtype=np.uint8)
    for x, y in centres:
        cv2.circle(mask, (round(x), round(y)), RADIUS, 255, thickness=-1)
    return mask


def count(spec, mask: np.ndarray | ImageFrame, **params) -> ObjectSet:  # type: ignore[no-untyped-def]
    frame = mask if isinstance(mask, ImageFrame) else gray_frame(mask)
    return spec.execute({"mask": frame}, params)["objects"]


def grid(rows: int, cols: int, spacing: float, origin: tuple[float, float] = (40, 40)):  # type: ignore[no-untyped-def]
    return [
        (origin[0] + c * spacing, origin[1] + r * spacing) for r in range(rows) for c in range(cols)
    ]


def triangle(x: float, y: float, spacing: float) -> list[tuple[float, float]]:
    return [(x, y), (x + spacing, y), (x + spacing / 2, y + spacing * math.sqrt(3) / 2)]


SEPARATE = grid(3, 4, spacing=60)  # 12 discs, 30 px gaps
# 2 pairs + 1 triangle + 2 singles, discs touching with ~1 px overlap.
TOUCHING = [
    (50, 50), (79, 50),
    (200, 50), (229, 50),
    *triangle(60, 150, 29),
    (300, 200), (350, 250),
]  # fmt: skip
OVERLAPPING_TRIANGLE = triangle(150, 120, 24)  # 6 px overlap per pair


def test_contours_count_separate_objects_exactly() -> None:
    found = count(counting.count_contours, discs_mask(SEPARATE))

    assert found.count == 12 == len(found.objects)
    assert found.method == "count.contours@1"


def test_contours_merge_touching_objects() -> None:
    # Known limit: 9 touching discs form 5 blobs.
    assert count(counting.count_contours, discs_mask(TOUCHING)).count == 5


def test_distance_peaks_split_touching_objects_exactly() -> None:
    found = count(counting.count_distance_peaks, discs_mask(TOUCHING), min_distance=8)

    assert found.count == 9
    areas = [obj.attributes["area_px"] for obj in found.objects]
    assert max(areas) < 1.3 * min(areas)  # pieces are single discs, not fragments


def test_distance_peaks_do_not_split_separate_objects() -> None:
    assert count(counting.count_distance_peaks, discs_mask(SEPARATE), min_distance=8).count == 12


def test_distance_peaks_overcount_heavily_overlapping_clusters() -> None:
    # Known limit: with ~20 % overlap the cluster centre becomes its own peak.
    found = count(counting.count_distance_peaks, discs_mask(OVERLAPPING_TRIANGLE), min_distance=8)

    assert found.count == 4


def test_area_estimate_counts_clusters_by_area() -> None:
    found = count(counting.count_area_estimate, discs_mask(TOUCHING))

    assert found.count == 9
    assert len(found.objects) == 5
    assert sorted(obj.attributes["estimated_count"] for obj in found.objects) == [1, 1, 2, 2, 3]


def test_area_estimate_handles_overlap_with_explicit_unit_area() -> None:
    found = count(
        counting.count_area_estimate,
        discs_mask(OVERLAPPING_TRIANGLE),
        unit_area=math.pi * RADIUS**2 * 0.97,
    )

    assert found.count == 3


def test_area_estimate_needs_a_reference_when_no_blob_is_single() -> None:
    with pytest.raises(InputValidationError, match="unit_area"):
        count(counting.count_area_estimate, discs_mask(OVERLAPPING_TRIANGLE))


def test_min_area_drops_noise_specks() -> None:
    mask = discs_mask(SEPARATE)
    rng = np.random.default_rng(7)
    for y, x in rng.integers(0, 300, size=(40, 2)):
        mask[y, x] = 255

    assert count(counting.count_contours, mask).count == 12
    assert count(counting.count_contours, mask, min_area=0).count > 12


def test_shape_filters_reject_elongated_objects() -> None:
    mask = discs_mask(SEPARATE[:4])
    cv2.rectangle(mask, (60, 200), (200, 210), 255, thickness=-1)  # a 140x10 bar

    assert count(counting.count_contours, mask).count == 5
    assert count(counting.count_contours, mask, min_circularity=0.6).count == 4
    assert count(counting.count_contours, mask, max_aspect_ratio=3).count == 4


def test_exclude_border_drops_cut_off_objects() -> None:
    mask = discs_mask([*SEPARATE[:3], (5, 150), (395, 150)])

    assert count(counting.count_contours, mask).count == 5
    assert count(counting.count_contours, mask, exclude_border=True).count == 3


def test_objects_are_in_reading_order_with_stable_geometry() -> None:
    found = count(counting.count_contours, discs_mask(SEPARATE))

    centroids = [obj.centroid for obj in found.objects]
    assert centroids[0] == pytest.approx((40, 40), abs=0.1)
    assert centroids[-1] == pytest.approx((220, 160), abs=0.1)
    first = found.objects[0]
    assert first.bbox.width == pytest.approx(2 * RADIUS, abs=1)
    # The outline runs through pixel centres: about half a pixel inside the disc edge.
    assert first.area == pytest.approx(math.pi * (RADIUS - 0.5) ** 2, rel=0.03)
    assert first.attributes["circularity"] > 0.85


def test_object_coordinates_are_reported_in_the_source_image() -> None:
    # Crop then downscale, count on the small mask, and expect source coordinates.
    source = gray_frame(discs_mask(SEPARATE))
    cropped = transform.crop.execute(
        {"image": source}, {"x": 100, "y": 0, "width": 200, "height": 300}
    )["image"]
    small = transform.resize.execute({"image": cropped}, {"scale": 0.5})["image"]
    mask = segment.threshold.execute({"image": small}, {"method": "fixed", "value": 127})["image"]

    found = count(counting.count_contours, mask, min_area=5, exclude_border=True)

    expected = sorted((x, y) for x, y in SEPARATE if 100 + RADIUS < x < 300 - RADIUS)
    reported = sorted(obj.centroid for obj in found.objects)
    assert len(reported) == len(expected)
    assert np.allclose(reported, expected, atol=1.0)
    assert found.objects[0].area == pytest.approx(math.pi * RADIUS**2, rel=0.1)


def test_counting_rejects_color_input() -> None:
    color = ImageFrame(data=np.zeros((10, 10, 3), dtype=np.uint8), color=ColorSpace.BGR)

    with pytest.raises(InputValidationError, match="single-channel mask"):
        count(counting.count_contours, color)


def test_flatten_background_makes_global_threshold_work_under_uneven_light() -> None:
    # Bright parts 50 levels above a background ramping from 40 to 200.
    truth = discs_mask(SEPARATE)
    ramp = np.tile(np.linspace(40, 200, 400), (300, 1))
    image = gray_frame(np.clip(ramp + 50 * (truth > 0), 0, 255).astype(np.uint8))

    def otsu_count(frame: ImageFrame) -> int:
        mask = segment.threshold.execute({"image": frame}, {"method": "otsu"})["image"]
        return count(counting.count_contours, mask, min_area=100).count

    flat = preprocess.flatten_background.execute(
        {"image": image}, {"objects": "bright", "kernel_size": 61}
    )["image"]

    assert otsu_count(image) != 12
    assert otsu_count(flat) == 12


def test_flatten_background_supports_dark_objects() -> None:
    truth = discs_mask(SEPARATE)
    ramp = np.tile(np.linspace(120, 240, 400), (300, 1))
    image = gray_frame(np.clip(ramp - 60 * (truth > 0), 0, 255).astype(np.uint8))

    flat = preprocess.flatten_background.execute(
        {"image": image}, {"objects": "dark", "kernel_size": 61}
    )["image"]
    mask = segment.threshold.execute({"image": flat}, {"method": "otsu", "invert": True})["image"]

    assert count(counting.count_contours, mask, min_area=100).count == 12
