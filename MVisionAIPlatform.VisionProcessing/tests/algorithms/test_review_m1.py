"""Regression tests for issues found in the M1 code review."""

import math

import cv2
import numpy as np
import pytest
from synthetic import bgr_frame, gray_frame

from vision_processing.errors import ImageError, InputValidationError
from vision_processing.imaging import ColorSpace, ImageFrame, decode_image, geometry
from vision_processing.operations import preprocess, segment, transform
from vision_processing.operations.base import ExecutionContext

MAX_OUTPUT_PIXELS = 50_000_000


def run(spec, frame: ImageFrame, **params) -> ImageFrame:  # type: ignore[no-untyped-def]
    return spec.execute({"image": frame}, params)["image"]


def gaussian_blob(width: int, height: int, x: float, y: float, sigma: float = 4.0) -> np.ndarray:
    ys, xs = np.indices((height, width))
    blob = 255 * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma**2))
    return blob.astype(np.uint8)


def weighted_centroid(image: np.ndarray) -> tuple[float, float]:
    weights = image.astype(np.float64)
    ys, xs = np.indices(weights.shape)
    return float((xs * weights).sum() / weights.sum()), float((ys * weights).sum() / weights.sum())


@pytest.mark.parametrize(
    ("spec", "params"),
    [
        (transform.resize, {"width": 10**6, "height": 10**6}),
        (transform.resize, {"scale": 16}),
        (transform.perspective, {"points": [(0, 0), (1e5, 0), (1e5, 1e5), (0, 1e5)]}),
        (
            transform.perspective,
            {"points": [(0, 0), (9, 0), (9, 9), (0, 9)], "width": 100_000, "height": 100_000},
        ),
    ],
)
def test_oversized_output_is_rejected_as_caller_error(spec, params) -> None:  # type: ignore[no-untyped-def]
    frame = gray_frame(np.zeros((2000, 2000), dtype=np.uint8))

    with pytest.raises(InputValidationError, match="too large"):
        run(spec, frame, **params)


@pytest.mark.parametrize(
    ("spec", "params"),
    [
        (transform.perspective, {"points": [(0, 0), (math.nan, 0), (9, 9), (0, 9)]}),
        (transform.perspective, {"points": [(0, 0), (math.inf, 0), (9, 9), (0, 9)]}),
        (segment.threshold, {"method": "adaptive_mean", "offset": math.nan}),
    ],
)
def test_nan_and_inf_params_are_rejected(spec, params) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(InputValidationError):
        run(spec, gray_frame(np.zeros((20, 20), dtype=np.uint8)), **params)


@pytest.mark.parametrize(
    ("interpolation", "scale", "tol"),
    [
        ("linear", 0.5, 0.05),
        ("linear", 2.0, 0.05),
        ("area", 0.3, 0.05),
        ("cubic", 1.7, 0.05),
        # At 0.5 each output centre falls exactly between two source pixels, so nearest
        # must pick one: up to 0.5 px per axis is inherent, not a transform error.
        ("nearest", 0.5, 0.75),
        # 0.3 is the case that exposed plain INTER_NEAREST (about 1.7 px off).
        ("nearest", 0.3, 0.3),
    ],
)
def test_resize_mapping_is_sub_pixel_accurate(interpolation: str, scale: float, tol: float) -> None:
    frame = gray_frame(gaussian_blob(200, 120, x=61.0, y=37.0))

    result = run(transform.resize, frame, scale=scale, interpolation=interpolation)

    back = result.to_source_points([weighted_centroid(np.asarray(result.data))])[0]
    assert np.hypot(back[0] - 61.0, back[1] - 37.0) <= tol


def test_scaling_matrix_aligns_pixel_centres() -> None:
    # The source centre of the first output pixel is 0.5/s - 0.5.
    matrix = geometry.scaling(0.5, 0.5)

    assert np.allclose(geometry.map_points(matrix, [(0.5, 0.5)]), [(0.0, 0.0)])


def test_frame_transform_is_copied_and_read_only() -> None:
    matrix = geometry.translation(1, 2)
    frame = ImageFrame(
        data=np.zeros((4, 4), dtype=np.uint8), color=ColorSpace.GRAY, transform=matrix
    )
    matrix[0, 2] = 99
    derived = frame.derive(frame.data)

    assert frame.transform[0, 2] == 1
    with pytest.raises(ValueError):
        frame.transform[0, 0] = 5
    assert derived.transform[0, 2] == 1


@pytest.mark.parametrize(
    "matrix",
    [np.zeros((3, 3)), np.full((3, 3), np.nan), np.eye(3, dtype=np.int64)[:2]],
)
def test_frame_rejects_unusable_transforms(matrix: np.ndarray) -> None:
    with pytest.raises(ValueError):
        ImageFrame(data=np.zeros((4, 4), dtype=np.uint8), color=ColorSpace.GRAY, transform=matrix)


def test_decoder_failure_inside_opencv_is_an_image_error(monkeypatch: pytest.MonkeyPatch) -> None:
    ok, png = cv2.imencode(".png", np.zeros((4, 4), dtype=np.uint8))
    assert ok

    def failing_decode(*args: object) -> None:
        raise cv2.error("simulated codec failure")

    monkeypatch.setattr(cv2, "imdecode", failing_decode)

    with pytest.raises(ImageError, match="cannot be decoded"):
        decode_image(png.tobytes())


def test_morphology_rejects_even_kernel() -> None:
    with pytest.raises(InputValidationError):
        run(
            segment.morphology,
            gray_frame(np.zeros((10, 10), dtype=np.uint8)),
            operation="dilate",
            kernel_size=4,
        )


@pytest.mark.parametrize(
    ("spec", "params"),
    [
        (preprocess.blur, {}),
        (preprocess.sharpen, {}),
        (segment.morphology, {"operation": "open"}),
    ],
)
def test_hsv_input_is_rejected_where_hue_would_wrap(spec, params) -> None:  # type: ignore[no-untyped-def]
    hsv = ImageFrame(data=np.zeros((8, 8, 3), dtype=np.uint8), color=ColorSpace.HSV)

    with pytest.raises(InputValidationError, match="gray or BGR"):
        run(spec, hsv, **params)


def test_bgr_morphology_still_works() -> None:
    data = np.zeros((10, 10, 3), dtype=np.uint8)
    data[5, 5] = 255

    result = run(segment.morphology, bgr_frame(data), operation="dilate", kernel_size=3)

    assert result.data[4, 5, 0] == 255


@pytest.mark.parametrize(
    ("spec", "params"),
    [
        (transform.resize, {"scale": 2}),
        (transform.rotate, {"angle": 45}),
        (transform.perspective, {"points": [(0, 0), (19, 0), (19, 19), (0, 19)]}),
    ],
)
def test_output_limit_comes_from_the_execution_context(spec, params) -> None:  # type: ignore[no-untyped-def]
    frame = gray_frame(np.zeros((20, 20), dtype=np.uint8))
    small = ExecutionContext(max_output_pixels=100)

    with pytest.raises(InputValidationError, match="too large") as error:
        spec.execute({"image": frame}, params, small)
    assert error.value.details["max_pixels"] == 100
    assert spec.execute({"image": frame}, params, ExecutionContext())["image"].width > 0


def test_service_passes_the_configured_pixel_limit(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from vision_processing.service import build_service
    from vision_processing.settings import Settings

    settings = Settings(
        _env_file=None,
        pipelines_dir=tmp_path,
        models_dir=tmp_path,
        references_dir=tmp_path,
        max_image_pixels=1234,
    )

    assert build_service(settings).context.max_output_pixels == 1234
