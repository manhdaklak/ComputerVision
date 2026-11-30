import numpy as np
import pytest
from synthetic import bgr_frame, gray_frame

from vision_processing.errors import InputValidationError
from vision_processing.imaging import ColorSpace, ImageFrame, geometry
from vision_processing.operations import preprocess


def run(spec, frame: ImageFrame, **params) -> ImageFrame:  # type: ignore[no-untyped-def]
    return spec.execute({"image": frame}, params)["image"]


def noisy(base: int = 128, sigma: float = 20, shape: tuple[int, ...] = (64, 64)) -> np.ndarray:
    rng = np.random.default_rng(3)
    return np.clip(base + rng.normal(0, sigma, shape), 0, 255).astype(np.uint8)


def test_bgr_to_gray_uses_standard_weights() -> None:
    blue = np.zeros((4, 4, 3), dtype=np.uint8)
    blue[..., 0] = 255

    result = run(preprocess.color_convert, bgr_frame(blue), to="gray")

    assert result.color is ColorSpace.GRAY
    assert int(result.data[0, 0]) == 29  # 0.114 * 255


def test_conversion_without_direct_path_goes_through_bgr() -> None:
    data = np.random.default_rng(4).integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    hsv = run(preprocess.color_convert, bgr_frame(data), to="hsv")

    via_hsv = run(preprocess.color_convert, hsv, to="lab")
    direct = run(preprocess.color_convert, bgr_frame(data), to="lab")

    assert via_hsv.color is ColorSpace.LAB
    assert np.abs(via_hsv.data.astype(int) - direct.data.astype(int)).max() <= 3


def test_pixel_operations_keep_the_frame_transform() -> None:
    frame = ImageFrame(data=noisy(), color=ColorSpace.GRAY, transform=geometry.translation(-5, -7))

    result = run(preprocess.blur, frame)

    assert np.array_equal(result.transform, frame.transform)


@pytest.mark.parametrize("method", ["gaussian", "box", "median"])
def test_blur_reduces_noise(method: str) -> None:
    data = noisy()

    result = run(preprocess.blur, gray_frame(data), method=method, kernel_size=5)

    assert result.data.std() < data.std() * 0.5


def test_median_blur_removes_an_isolated_speck_exactly() -> None:
    data = np.full((15, 15), 100, dtype=np.uint8)
    data[7, 7] = 255

    result = run(preprocess.blur, gray_frame(data), method="median", kernel_size=3)

    assert np.all(result.data == 100)


def test_even_kernel_size_is_rejected() -> None:
    with pytest.raises(InputValidationError):
        run(preprocess.blur, gray_frame(noisy()), kernel_size=4)


@pytest.mark.parametrize("method", ["nl_means", "bilateral"])
def test_denoise_reduces_noise_and_keeps_brightness(method: str) -> None:
    data = noisy()

    result = run(preprocess.denoise, gray_frame(data), method=method, strength=25)

    assert result.data.std() < data.std() * 0.6
    assert abs(float(result.data.mean()) - float(data.mean())) < 3


def test_denoise_supports_color() -> None:
    data = noisy(shape=(32, 32, 3))

    result = run(preprocess.denoise, bgr_frame(data), strength=20)

    assert result.color is ColorSpace.BGR
    assert result.data.std() < data.std()


def test_denoise_rejects_hsv() -> None:
    hsv = ImageFrame(data=np.zeros((8, 8, 3), dtype=np.uint8), color=ColorSpace.HSV)

    with pytest.raises(InputValidationError, match="gray or BGR"):
        run(preprocess.denoise, hsv)


def test_sharpen_increases_edge_contrast() -> None:
    data = np.full((20, 40), 50, dtype=np.uint8)
    data[:, 20:] = 150

    result = run(preprocess.sharpen, gray_frame(data), sigma=1.5, amount=1.0)

    assert result.data[10, 21] > 150
    assert result.data[10, 18] < 50
    assert result.data[10, 0] == 50


RAMP = np.tile(np.linspace(100, 120, 64, dtype=np.uint8), (64, 1))


def test_clahe_stretches_low_contrast_gray() -> None:
    # One tile with a high clip limit is plain histogram equalisation: near full range.
    full = run(preprocess.clahe, gray_frame(RAMP), clip_limit=40, tile_grid=1)
    # The default clip limit stretches less, by design.
    limited = run(preprocess.clahe, gray_frame(RAMP))

    assert np.ptp(full.data) > 200
    assert np.ptp(RAMP) < np.ptp(limited.data) < np.ptp(full.data)


def test_clahe_on_color_changes_lightness_only() -> None:
    result = run(preprocess.clahe, bgr_frame(np.dstack([RAMP] * 3)), clip_limit=40, tile_grid=1)

    channels = result.data.astype(int)
    assert np.abs(channels[..., 0] - channels[..., 2]).max() <= 2  # still neutral gray
    assert np.ptp(result.data[..., 1]) > 150
