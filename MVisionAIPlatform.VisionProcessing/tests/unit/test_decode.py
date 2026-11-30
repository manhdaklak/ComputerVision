import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image
from synthetic import encode

from vision_processing.errors import ImageError, ImageTooLargeError
from vision_processing.imaging import ColorSpace, ImageLimits, decode_image


def _rng_image(shape: tuple[int, ...]) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, size=shape, dtype=np.uint8)


def test_png_color_round_trip_is_lossless() -> None:
    original = _rng_image((24, 32, 3))

    decoded = decode_image(encode(original))

    assert decoded.frame.color is ColorSpace.BGR
    assert np.array_equal(decoded.frame.data, original)
    meta = decoded.metadata
    assert (meta.format, meta.width, meta.height, meta.channels) == ("PNG", 32, 24, 3)
    assert meta.size_bytes == len(encode(original))


def test_gray_png_stays_single_channel() -> None:
    decoded = decode_image(encode(_rng_image((10, 12))))

    assert decoded.frame.color is ColorSpace.GRAY
    assert decoded.frame.data.shape == (10, 12)


def test_sixteen_bit_png_is_reduced_to_eight_bit() -> None:
    original = np.full((8, 8), 65535, dtype=np.uint16)

    decoded = decode_image(encode(original))

    assert decoded.frame.data.dtype == np.uint8
    assert decoded.frame.data.max() == 255


def test_alpha_channel_is_dropped() -> None:
    rgba = np.zeros((6, 6, 4), dtype=np.uint8)
    rgba[..., 2] = 255

    decoded = decode_image(encode(rgba))

    assert decoded.frame.color is ColorSpace.BGR
    assert decoded.frame.data.shape == (6, 6, 3)


@pytest.mark.parametrize(
    ("extension", "image_format"), [(".jpg", "JPEG"), (".bmp", "BMP"), (".tiff", "TIFF")]
)
def test_other_supported_formats_decode(extension: str, image_format: str) -> None:
    decoded = decode_image(encode(_rng_image((16, 20, 3)), extension))

    assert decoded.metadata.format == image_format
    assert (decoded.frame.width, decoded.frame.height) == (20, 16)


@pytest.mark.parametrize("data", [b"", b"not an image at all"])
def test_empty_or_garbage_bytes_are_rejected(data: bytes) -> None:
    with pytest.raises(ImageError) as caught:
        decode_image(data)

    assert caught.value.code == "IMAGE_INVALID"


def test_unsupported_format_is_rejected() -> None:
    buffer = io.BytesIO()
    Image.new("L", (4, 4)).save(buffer, format="GIF")

    with pytest.raises(ImageError, match="Unsupported"):
        decode_image(buffer.getvalue())


def test_truncated_png_is_rejected() -> None:
    data = encode(_rng_image((64, 64, 3)))

    with pytest.raises(ImageError):
        decode_image(data[: len(data) // 2])


def test_byte_limit_is_enforced_before_decoding() -> None:
    data = encode(_rng_image((16, 16)))

    with pytest.raises(ImageTooLargeError) as caught:
        decode_image(data, ImageLimits(max_bytes=len(data) - 1))

    assert caught.value.details["max_bytes"] == len(data) - 1


def test_pixel_limit_is_enforced() -> None:
    with pytest.raises(ImageTooLargeError):
        decode_image(encode(_rng_image((20, 20))), ImageLimits(max_pixels=399))


def _png_header_only(width: int, height: int) -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(kind + payload)
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


@pytest.mark.parametrize("side", [8_000, 60_000])
def test_huge_declared_dimensions_are_rejected_from_header(side: int) -> None:
    # A few dozen bytes that claim a 64 MP / 3.6 GP image: must fail before any decode.
    with pytest.raises(ImageTooLargeError):
        decode_image(_png_header_only(side, side))
