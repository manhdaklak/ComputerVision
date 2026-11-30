"""Image representation, decoding and coordinate geometry."""

from vision_processing.imaging.decode import DecodedImage, ImageLimits, ImageMetadata, decode_image
from vision_processing.imaging.frame import ColorSpace, ImageFrame

__all__ = [
    "ColorSpace",
    "DecodedImage",
    "ImageFrame",
    "ImageLimits",
    "ImageMetadata",
    "decode_image",
]
