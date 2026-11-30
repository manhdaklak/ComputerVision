"""The image value passed between operations."""

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from vision_processing.imaging import geometry


class ColorSpace(StrEnum):
    GRAY = "gray"
    BGR = "bgr"
    HSV = "hsv"
    LAB = "lab"

    @property
    def channels(self) -> int:
        return 1 if self is ColorSpace.GRAY else 3


@dataclass(frozen=True, slots=True, eq=False)
class ImageFrame:
    """An 8-bit image plus the transform from the original (source) image to this frame.

    ``data`` is stored as a read-only view (not a copy) to catch accidental in-place writes
    by operations; it still shares memory with the array it was built from. ``transform``
    is copied and read-only, so frames in a chain never share a mutable matrix.
    """

    data: NDArray[np.uint8]
    color: ColorSpace
    transform: geometry.Matrix = field(default_factory=geometry.identity)

    def __post_init__(self) -> None:
        if self.data.dtype != np.uint8:
            raise ValueError(f"ImageFrame requires uint8 data, got {self.data.dtype}.")
        expected_shape_ok = (
            self.data.ndim == 2
            if self.color is ColorSpace.GRAY
            else self.data.ndim == 3 and self.data.shape[2] == 3
        )
        if not expected_shape_ok:
            raise ValueError(
                f"Array of shape {self.data.shape} does not match color space {self.color}."
            )
        transform = np.array(self.transform, dtype=np.float64)
        if transform.shape != (3, 3):
            raise ValueError("transform must be a 3x3 matrix.")
        if not np.all(np.isfinite(transform)) or abs(np.linalg.det(transform)) < 1e-12:
            raise ValueError("transform must be finite and invertible.")
        transform.flags.writeable = False
        object.__setattr__(self, "transform", transform)
        view = self.data.view()
        view.flags.writeable = False
        object.__setattr__(self, "data", view)

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def channels(self) -> int:
        return self.color.channels

    def derive(
        self,
        data: NDArray[np.uint8],
        *,
        color: ColorSpace | None = None,
        step: geometry.Matrix | None = None,
    ) -> "ImageFrame":
        """New frame from this one; ``step`` maps this frame's coordinates to the new frame's."""
        transform = self.transform if step is None else step @ self.transform
        return ImageFrame(data=data, color=color or self.color, transform=transform)

    def to_source_points(self, points: ArrayLike) -> NDArray[np.float64]:
        """Map (N, 2) points in this frame back to the original image."""
        return geometry.map_points(np.linalg.inv(self.transform), points)
