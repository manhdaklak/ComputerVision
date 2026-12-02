"""Tray inspection: image quality gate, tray localisation, and counting inside the tray."""

import cv2
import numpy as np
import pytest
from paths import SHIPPED_PIPELINES_DIR
from synthetic import bgr_frame, gray_frame, tray_scene

from vision_processing.errors import ImageQualityError, InputValidationError, TrayNotFoundError
from vision_processing.imaging import ImageFrame
from vision_processing.operations import quality, tray
from vision_processing.operations.registry import default_registry
from vision_processing.pipeline.catalog import PipelineCatalog
from vision_processing.pipeline.runner import run_pipeline


def run(spec, frame: ImageFrame, **params) -> ImageFrame:  # type: ignore[no-untyped-def]
    return spec.execute({"image": frame}, params)["image"]


# --- quality.check -------------------------------------------------------------------


def test_good_image_passes_unchanged() -> None:
    image, _, _ = tray_scene(0)
    frame = gray_frame(image)

    assert run(quality.check, frame) is frame


@pytest.mark.parametrize(
    ("image", "params", "failed"),
    [
        (np.full((200, 300), 8, np.uint8), {}, "brightness_low"),
        (np.full((200, 300), 250, np.uint8), {}, "brightness_high"),
        (np.full((200, 300), 120, np.uint8), {}, "contrast_low"),
        (np.where(np.indices((200, 300))[1] < 240, 0, 200).astype(np.uint8), {}, "clipped_dark"),
        (np.where(np.indices((200, 300))[1] < 240, 255, 60).astype(np.uint8), {}, "clipped_bright"),
    ],
)
def test_poor_images_are_rejected_with_measurements(
    image: np.ndarray, params: dict, failed: str
) -> None:
    with pytest.raises(ImageQualityError) as error:
        run(quality.check, gray_frame(image), **params)

    assert error.value.code == "IMAGE_QUALITY"
    assert failed in error.value.details["failed"]
    assert set(error.value.details["metrics"]) == {
        "brightness",
        "contrast",
        "clipped_dark",
        "clipped_bright",
        "sharpness",
    }


@pytest.mark.parametrize(
    "scene",
    [
        # Empty or sparse trays barely differ from the table, but the image is fine.
        {"items": 0, "tray_level": 80, "noise": 2},
        {"items": 2, "tray_level": 80, "noise": 2},
        # Black conveyor, or a saturated backlight around the tray.
        {"table_level": 0, "noise": 1},
        {"table_level": 255, "noise": 1},
    ],
)
def test_normal_production_scenes_pass_the_default_gate(scene: dict) -> None:
    image, _, _ = tray_scene(0, **scene)

    run(quality.check, gray_frame(image))


def test_blur_is_rejected_when_a_sharpness_floor_is_set() -> None:
    image, _, _ = tray_scene(0)
    blurred = cv2.GaussianBlur(image, (0, 0), 8)

    run(quality.check, gray_frame(image), min_sharpness=20)
    with pytest.raises(ImageQualityError, match="sharpness"):
        run(quality.check, gray_frame(blurred), min_sharpness=20)


def test_colour_images_are_measured_on_luminance() -> None:
    image, _, _ = tray_scene(0)

    run(quality.check, bgr_frame(np.dstack([image] * 3)))


def test_brightness_range_must_be_ordered() -> None:
    with pytest.raises(InputValidationError):
        run(
            quality.check,
            gray_frame(np.zeros((5, 5), np.uint8)),
            min_brightness=200,
            max_brightness=100,
        )


def _small_box() -> np.ndarray:
    image = np.full((600, 800), 60, np.uint8)
    cv2.rectangle(image, (300, 250), (380, 310), 120, -1)  # 1% of the image
    return image


# --- tray.locate -----------------------------------------------------------------------


def corner_error(frame: ImageFrame, corners: np.ndarray, inset: float) -> float:
    """Largest distance between the output's corners mapped to the source and the expected
    inset tray corners (tray corners moved towards the centre by ``inset``)."""
    w, h = frame.width - 1, frame.height - 1
    mapped = frame.to_source_points([(0, 0), (w, 0), (w, h), (0, h)])
    # Inset by the same fraction along each side of the tray quadrilateral.
    tl, tr, br, bl = corners

    def lerp(a, b, t):  # type: ignore[no-untyped-def]
        return a + (b - a) * t

    expected = []
    for u, v in ((inset, inset), (1 - inset, inset), (1 - inset, 1 - inset), (inset, 1 - inset)):
        expected.append(lerp(lerp(tl, tr, u), lerp(bl, br, u), v))
    return float(np.max(np.linalg.norm(mapped - np.array(expected), axis=1)))


@pytest.mark.parametrize(
    ("angle", "tilt"),
    [(0.0, 0.0), (8.0, 0.0), (-12.0, 0.0), (0.0, 0.08), (5.0, 0.06)],
)
def test_tray_is_found_and_rectified(angle: float, tilt: float) -> None:
    image, _, corners = tray_scene(1, angle=angle, tilt=tilt)

    found = run(tray.locate, gray_frame(image), inset=0.03)

    assert corner_error(found, corners, 0.03) < 4
    assert 0.6 < found.height / found.width < 0.8  # 900x660 tray, minus the inset


@pytest.mark.parametrize("contrast_to_table", [30, -30, 60])
def test_tray_brighter_or_darker_than_the_table(contrast_to_table: int) -> None:
    image, _, corners = tray_scene(2, tray_level=100, table_level=100 - contrast_to_table)

    found = run(tray.locate, gray_frame(image), inset=0.0)

    assert corner_error(found, corners, 0.0) < 4


def test_inset_removes_the_rim() -> None:
    image, _, _ = tray_scene(3, rim=True, contrast=0)  # only the rim is bright

    found = run(tray.locate, gray_frame(image), inset=0.03)

    assert found.data.max() < 140  # rim level is 140; tray floor 90 plus noise


@pytest.mark.parametrize(
    ("image", "reason"),
    [
        (
            np.random.default_rng(0).normal(80, 5, (600, 800)).clip(0, 255).astype(np.uint8),
            "no_outline",
        ),
        (_small_box(), "too_small"),
        (tray_scene(4, angle=30)[0][:500, :700], "border"),
    ],
)
def test_missing_or_cut_off_tray_is_reported(image: np.ndarray, reason: str) -> None:
    with pytest.raises(TrayNotFoundError) as error:
        run(tray.locate, gray_frame(image))

    assert error.value.code == "TRAY_NOT_FOUND"
    assert error.value.details["reason"] == reason


def test_rounded_corners_are_found_where_the_sides_meet() -> None:
    image, _, corners = tray_scene(8, corner_radius=60, angle=6)

    found = run(tray.locate, gray_frame(image), inset=0.0)

    assert corner_error(found, corners, 0.0) < 4


@pytest.mark.parametrize("dark", [False, True])
def test_object_touching_the_tray_from_outside_does_not_widen_it(dark: bool) -> None:
    image, centres, corners = tray_scene(0)
    image[300:400, 1052:1152] = 100 if dark else 160  # e.g. a box left against the tray

    found = run(tray.locate, gray_frame(image), inset=0.0)

    assert corner_error(found, corners, 0.0) < 4
    count = run_pipeline(CATALOG.get("count-tray").compiled, gray_frame(image)).slots["objects"]
    assert count.count == len(centres)


def test_largest_outline_cut_off_does_not_hide_a_complete_tray() -> None:
    image = np.full((900, 1200), 60, np.uint8)
    cv2.rectangle(image, (60, 250), (460, 550), 95, -1)  # the tray, fully visible
    cv2.rectangle(image, (650, 80), (1250, 820), 140, -1)  # bigger box, cut by the border

    # Smaller outlines are only tried when the tray's shape identifies it.
    with pytest.raises(TrayNotFoundError):
        run(tray.locate, gray_frame(image), inset=0.0)
    found = run(tray.locate, gray_frame(image), inset=0.0, aspect_ratio=400 / 300)

    corners = np.array([(60, 250), (460, 250), (460, 550), (60, 550)], dtype=np.float64)
    assert corner_error(found, corners, 0.0) < 4


@pytest.mark.parametrize("angle", [44.0, 44.9, 45.1, 46.0, -44.9, 90.0])
def test_output_is_landscape_whatever_the_rotation(angle: float) -> None:
    rectangle = np.array([(-450, -330), (450, -330), (450, 330), (-450, 330)], np.float64)
    radians = np.radians(angle)
    rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    quad = rectangle @ rotation.T + (600, 450)

    ordered = tray._ordered(np.random.default_rng(1).permutation(quad))

    top, side = ordered[1] - ordered[0], ordered[2] - ordered[1]
    assert np.linalg.norm(top) > np.linalg.norm(side)
    assert (
        top[0] * side[1] - top[1] * side[0] > 0
    )  # clockwise on screen (y down), so the image is not mirrored


def test_unexpected_aspect_ratio_is_rejected() -> None:
    image, _, _ = tray_scene(5)  # 900x660, ratio 1.36

    run(tray.locate, gray_frame(image), aspect_ratio=1.36)
    with pytest.raises(TrayNotFoundError, match="aspect"):
        run(tray.locate, gray_frame(image), aspect_ratio=2.0)


def test_round_shape_is_not_a_tray() -> None:
    image = np.full((600, 800), 60, np.uint8)
    cv2.circle(image, (400, 300), 250, 120, -1)

    with pytest.raises(TrayNotFoundError, match="rectangular"):
        run(tray.locate, gray_frame(image))


def test_fixed_mode_uses_the_given_corners() -> None:
    image, _, corners = tray_scene(6, angle=4)

    found = run(tray.locate, gray_frame(image), mode="fixed", points=corners.tolist(), inset=0.05)

    assert corner_error(found, corners, 0.05) < 1


@pytest.mark.parametrize(
    "params",
    [
        {"mode": "fixed"},
        {"mode": "auto", "points": [(0, 0), (9, 0), (9, 9), (0, 9)]},
        {"mode": "fixed", "points": [(0, 0), (90, 0), (90, 40), (0, 40)]},  # beyond 50x50
        {"min_area": 0.9, "max_area": 0.5},
    ],
)
def test_invalid_locate_params(params: dict) -> None:
    with pytest.raises(InputValidationError):
        run(tray.locate, gray_frame(np.zeros((50, 50), np.uint8)), **params)


# --- count-tray pipeline ----------------------------------------------------------------

CATALOG = PipelineCatalog.load(SHIPPED_PIPELINES_DIR, default_registry())


@pytest.mark.parametrize("items", [0, 1, 3])
def test_empty_and_sparse_trays_are_counted_exactly(items: int) -> None:
    for seed in range(3):
        image, centres, _ = tray_scene(seed, items=items)

        found = run_pipeline(CATALOG.get("count-tray").compiled, gray_frame(image)).slots["objects"]

        assert found.count == len(centres)


@pytest.mark.parametrize(
    "scene",
    [
        {},
        {"angle": 7.0, "gradient": True},
        {"contrast": 30},
        {"tilt": 0.06, "angle": -5.0, "contrast": 60},
        {"tray_level": 60, "table_level": 110},
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_count_tray_counts_every_part_in_source_coordinates(scene: dict, seed: int) -> None:
    image, centres, _ = tray_scene(seed, **scene)

    found = run_pipeline(CATALOG.get("count-tray").compiled, gray_frame(image)).slots["objects"]

    assert found.count == len(centres)
    for x, y in centres:
        nearest = min(np.hypot(o.centroid[0] - x, o.centroid[1] - y) for o in found.objects)
        assert nearest < 3


def dense_tray(pitch: int, radius: int, contrast: int) -> tuple[np.ndarray, int]:
    """A tray packed with a grid of parts covering most of its floor."""
    image, _, _ = tray_scene(0, items=0)
    count = 0
    for x in range(200, 1010, pitch):
        for y in range(170, 735, pitch):
            cv2.circle(image, (x, y), radius, 90 + contrast, -1)
            count += 1
    return image, count


@pytest.mark.parametrize(("pitch", "radius", "contrast"), [(46, 20, 120), (40, 17, 30)])
def test_densely_packed_tray_is_counted(pitch: int, radius: int, contrast: int) -> None:
    image, expected = dense_tray(pitch, radius, contrast)

    found = run_pipeline(CATALOG.get("count-tray").compiled, gray_frame(image)).slots["objects"]

    assert found.count == expected


def test_cut_off_tray_is_not_replaced_by_another_object() -> None:
    image, _, _ = tray_scene(0)
    image = np.ascontiguousarray(np.roll(image, -300, axis=1))
    image[:, -300:] = 60
    cv2.rectangle(image, (900, 250), (1150, 550), 200, -1)  # a sheet of paper

    with pytest.raises(TrayNotFoundError) as error:
        run(tray.locate, gray_frame(image))
    assert error.value.details["reason"] == "border"


@pytest.mark.parametrize("items", [0, 30])
def test_large_rounded_corners_are_masked_out(items: int) -> None:
    for seed in range(2):
        image, centres, _ = tray_scene(seed, items=items, corner_radius=120)

        found = run_pipeline(CATALOG.get("count-tray").compiled, gray_frame(image)).slots["objects"]

        assert found.count == len(centres)


def test_near_square_tray_keeps_its_top_side_on_top() -> None:
    # 590 wide, 600 tall: within a few percent of square, so the top side stays on top
    # instead of the image turning by 90 degrees.
    quad = np.array([(300, 150), (890, 150), (890, 750), (300, 750)], dtype=np.float64)

    ordered = tray._ordered(quad[[2, 0, 3, 1]])

    assert np.allclose(ordered[0], (300, 150))
