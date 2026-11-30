"""Validated decoding of encoded image bytes into an ImageFrame."""

import io
import warnings
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from vision_processing.errors import ImageError, ImageTooLargeError
from vision_processing.imaging.frame import ColorSpace, ImageFrame

SUPPORTED_FORMATS = ("PNG", "JPEG", "BMP", "TIFF")

# Pillow warns about large headers; our own pixel limit is the check that matters.
# Set once at import because warnings.catch_warnings() is not thread-safe and decoding
# runs in a thread pool.
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)


@dataclass(frozen=True, slots=True)
class ImageLimits:
    max_bytes: int = 50 * 1024 * 1024
    # Pillow refuses headers above ~179 MP on its own, which caps this value in practice.
    max_pixels: int = 50_000_000


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    format: str
    width: int
    height: int
    channels: int
    size_bytes: int


@dataclass(frozen=True, slots=True)
class DecodedImage:
    frame: ImageFrame
    metadata: ImageMetadata


def decode_image(data: bytes, limits: ImageLimits | None = None) -> DecodedImage:
    """Decode PNG/JPEG/BMP/TIFF bytes to an 8-bit gray or BGR frame.

    Size limits are checked from the header before decoding, so an oversized image is
    rejected without allocating its pixel buffer. OpenCV defaults apply:

    - alpha is dropped (gray + alpha becomes BGR);
    - 16-bit data is shifted to 8-bit, so 12-bit camera data stored in 16 bits looks dark;
    - EXIF orientation is applied, so "source coordinates" are those of the upright image.
    """
    limits = limits or ImageLimits()
    if not data:
        raise ImageError("Image is empty.")
    if len(data) > limits.max_bytes:
        raise ImageTooLargeError(
            "Image exceeds the maximum size in bytes.",
            details={"size_bytes": len(data), "max_bytes": limits.max_bytes},
        )

    image_format, width, height = _probe(data)
    if width * height > limits.max_pixels:
        raise ImageTooLargeError(
            "Image exceeds the maximum number of pixels.",
            details={"width": width, "height": height, "max_pixels": limits.max_pixels},
        )

    try:
        array = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_ANYCOLOR)
    except cv2.error as exc:
        raise ImageError("Image data is corrupt or cannot be decoded.") from exc
    if array is None:
        raise ImageError("Image data is corrupt or cannot be decoded.")

    color = ColorSpace.GRAY if array.ndim == 2 else ColorSpace.BGR
    frame = ImageFrame(data=array, color=color)
    metadata = ImageMetadata(
        format=image_format,
        width=frame.width,
        height=frame.height,
        channels=frame.channels,
        size_bytes=len(data),
    )
    return DecodedImage(frame=frame, metadata=metadata)


def _probe(data: bytes) -> tuple[str, int, int]:
    """Read format and dimensions from the header only."""
    try:
        with Image.open(io.BytesIO(data), formats=SUPPORTED_FORMATS) as image:
            return str(image.format), image.width, image.height
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError("Image exceeds the maximum number of pixels.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageError(
            "Unsupported or unrecognised image format.",
            details={"supported_formats": list(SUPPORTED_FORMATS)},
        ) from exc
