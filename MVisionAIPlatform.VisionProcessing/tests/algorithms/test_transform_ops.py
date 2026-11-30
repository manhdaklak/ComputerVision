"""Geometric operations: pixel results and coordinate mapping back to the source image."""

import numpy as np
import pytest
from synthetic import bright_centroid, dot_image, gray_frame

from vision_processing.errors import InputValidationError
from vision_processing.imaging import ImageFrame
from vision_processing.operations import transform


def run(spec, frame: ImageFrame, **params) -> ImageFrame:  # type: ignore[no-untyped-def]
    return spec.execute({"image": frame}, params)["image"]


def assert_dot_maps_back(result: ImageFrame, source_xy: tuple[float, float], tol: float) -> None:
    found = bright_centroid(np.asarray(result.data))
    back = result.to_source_points([found])[0]
    assert np.hypot(*(back - source_xy)) <= tol, (found, back, source_xy)


def test_crop_returns_the_exact_region() -> None:
    data = np.arange(100 * 80, dtype=np.uint32).reshape(80, 100).astype(np.uint8)

    result = run(transform.crop, gray_frame(data), x=10, y=20, width=30, height=15)

    assert np.array_equal(result.data, data[20:35, 10:40])
    assert np.allclose(result.to_source_points([(0, 0)]), [(10, 20)])


def test_crop_outside_image_is_rejected() -> None:
    frame = gray_frame(np.zeros((50, 50), dtype=np.uint8))

    with pytest.raises(InputValidationError, match="outside"):
        run(transform.crop, frame, x=40, y=0, width=20, height=10)


@pytest.mark.parametrize(
    ("params", "size"),
    [
        ({"scale": 0.5}, (100, 50)),
        ({"width": 50}, (50, 25)),
        ({"height": 200}, (400, 200)),
        ({"width": 64, "height": 64}, (64, 64)),
    ],
)
def test_resize_output_size(params: dict[str, float], size: tuple[int, int]) -> None:
    result = run(transform.resize, gray_frame(np.zeros((100, 200), dtype=np.uint8)), **params)

    assert (result.width, result.height) == size


@pytest.mark.parametrize("params", [{}, {"scale": 2.0, "width": 10}])
def test_resize_requires_exactly_one_size_mode(params: dict[str, float]) -> None:
    with pytest.raises(InputValidationError):
        run(transform.resize, gray_frame(np.zeros((10, 10), dtype=np.uint8)), **params)


@pytest.mark.parametrize("scale", [0.5, 2.0, 3.0])
def test_resize_coordinates_map_back(scale: float) -> None:
    frame = gray_frame(dot_image(200, 100, x=61, y=37, radius=4))

    assert_dot_maps_back(run(transform.resize, frame, scale=scale), (61, 37), tol=0.75)


def test_rotate_90_matches_numpy_exactly() -> None:
    data = np.random.default_rng(1).integers(0, 256, size=(30, 50), dtype=np.uint8)

    result = run(transform.rotate, gray_frame(data), angle=90)

    assert np.array_equal(result.data, np.rot90(data, 1))


def test_rotate_with_expand_keeps_the_whole_image() -> None:
    white = np.full((60, 100), 255, dtype=np.uint8)

    result = run(transform.rotate, gray_frame(white), angle=30)

    assert (result.width, result.height) == (117, 102)
    assert abs(np.count_nonzero(result.data > 127) - white.size) / white.size < 0.02


def test_rotate_without_expand_keeps_size() -> None:
    result = run(
        transform.rotate, gray_frame(np.zeros((60, 100), dtype=np.uint8)), angle=30, expand=False
    )

    assert (result.width, result.height) == (100, 60)


@pytest.mark.parametrize("angle", [90, -37.5, 180, 12])
def test_rotate_coordinates_map_back(angle: float) -> None:
    frame = gray_frame(dot_image(160, 90, x=40, y=25, radius=4))

    assert_dot_maps_back(run(transform.rotate, frame, angle=angle), (40, 25), tol=0.75)


def test_perspective_on_axis_aligned_rectangle_equals_crop() -> None:
    data = np.random.default_rng(2).integers(0, 256, size=(80, 120), dtype=np.uint8)
    corners = [(10, 5), (69, 5), (69, 44), (10, 44)]

    result = run(transform.perspective, gray_frame(data), points=corners)

    assert (result.width, result.height) == (60, 40)
    assert np.array_equal(result.data, data[5:45, 10:70])


def test_perspective_coordinates_map_back_on_a_skewed_quad() -> None:
    frame = gray_frame(dot_image(200, 150, x=95, y=70, radius=4))
    quad = [(30, 20), (170, 35), (180, 130), (20, 120)]

    result = run(transform.perspective, frame, points=quad, width=150, height=100)

    assert_dot_maps_back(result, (95, 70), tol=1.0)


def test_perspective_rejects_degenerate_points() -> None:
    frame = gray_frame(np.zeros((50, 50), dtype=np.uint8))

    with pytest.raises(InputValidationError):
        run(transform.perspective, frame, points=[(0, 0), (10, 10), (20, 20), (30, 30)])


def test_chained_transforms_map_back_to_source() -> None:
    # The acceptance criterion for M1: crop + resize + rotate, error below 1 px.
    frame = gray_frame(dot_image(640, 480, x=300, y=210, radius=5))

    cropped = run(transform.crop, frame, x=100, y=50, width=400, height=300)
    resized = run(transform.resize, cropped, scale=0.6)
    rotated = run(transform.rotate, resized, angle=25)

    assert_dot_maps_back(rotated, (300, 210), tol=1.0)
