"""3x3 homogeneous transforms between image coordinate systems.

Coordinates use the pixel-centre convention of OpenCV: pixel (0, 0) covers [-0.5, 0.5].
"""

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

Matrix = NDArray[np.float64]


def identity() -> Matrix:
    return np.eye(3, dtype=np.float64)


def translation(dx: float, dy: float) -> Matrix:
    matrix = identity()
    matrix[0, 2] = dx
    matrix[1, 2] = dy
    return matrix


def scaling(sx: float, sy: float) -> Matrix:
    """Transform applied by ``cv2.resize`` with factors ``sx``, ``sy``.

    cv2.resize aligns pixel centres, so a pure scale is followed by a half-pixel shift.
    """
    matrix = identity()
    matrix[0, 0] = sx
    matrix[1, 1] = sy
    matrix[0, 2] = 0.5 * (sx - 1)
    matrix[1, 2] = 0.5 * (sy - 1)
    return matrix


def from_affine(affine: ArrayLike) -> Matrix:
    matrix = identity()
    matrix[:2, :] = np.asarray(affine, dtype=np.float64).reshape(2, 3)
    return matrix


def map_points(matrix: Matrix, points: ArrayLike) -> NDArray[np.float64]:
    """Apply ``matrix`` to ``points`` shaped (N, 2); returns (N, 2) float64."""
    array = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    if array.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    return cv2.perspectiveTransform(array, matrix).reshape(-1, 2)
