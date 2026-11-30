import numpy as np
import pytest

from vision_processing.imaging import ColorSpace, ImageFrame, geometry


def test_frame_exposes_dimensions() -> None:
    frame = ImageFrame(data=np.zeros((20, 30, 3), dtype=np.uint8), color=ColorSpace.BGR)

    assert (frame.width, frame.height, frame.channels) == (30, 20, 3)
    assert np.array_equal(frame.transform, np.eye(3))


@pytest.mark.parametrize(
    ("array", "color"),
    [
        (np.zeros((4, 4), dtype=np.float32), ColorSpace.GRAY),
        (np.zeros((4, 4, 3), dtype=np.uint8), ColorSpace.GRAY),
        (np.zeros((4, 4), dtype=np.uint8), ColorSpace.BGR),
        (np.zeros((4, 4, 4), dtype=np.uint8), ColorSpace.BGR),
        (np.zeros((4,), dtype=np.uint8), ColorSpace.GRAY),
    ],
)
def test_frame_rejects_inconsistent_arrays(array: np.ndarray, color: ColorSpace) -> None:
    with pytest.raises(ValueError):
        ImageFrame(data=array, color=color)


def test_frame_data_is_read_only_but_caller_array_is_untouched() -> None:
    array = np.zeros((4, 4), dtype=np.uint8)
    frame = ImageFrame(data=array, color=ColorSpace.GRAY)

    with pytest.raises(ValueError):
        frame.data[0, 0] = 1
    array[0, 0] = 7

    assert array.flags.writeable


def test_derive_composes_transforms_and_maps_back() -> None:
    frame = ImageFrame(data=np.zeros((10, 10), dtype=np.uint8), color=ColorSpace.GRAY)

    shifted = frame.derive(frame.data, step=geometry.translation(-3, -4))
    scaled = shifted.derive(frame.data, step=geometry.scaling(2, 2))

    forward = geometry.map_points(scaled.transform, [(5, 6)])
    assert np.allclose(scaled.to_source_points(forward), [(5, 6)])
    assert np.allclose(shifted.to_source_points([(0, 0)]), [(3, 4)])


def test_map_points_accepts_empty_input() -> None:
    assert geometry.map_points(geometry.identity(), []).shape == (0, 2)
