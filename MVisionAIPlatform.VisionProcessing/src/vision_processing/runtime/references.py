"""Reference ("golden") images for comparison-based inspection.

Images live in ``config/references`` and are named by file name in pipeline params.
They are read once and cached; names cannot leave the folder.
"""

import re
import threading
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vision_processing.errors import InputValidationError

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class ReferenceStore:
    def __init__(self, directory: Path) -> None:
        self._directory = directory.resolve()
        self._cache: dict[str, NDArray[np.uint8]] = {}
        self._lock = threading.Lock()

    def gray(self, name: str) -> NDArray[np.uint8]:
        """The reference as a read-only 8-bit gray image."""
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        path = self._resolve(name)
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise InputValidationError(
                f"Reference image '{name}' cannot be read.", details={"reference": name}
            )
        image.flags.writeable = False
        with self._lock:
            return self._cache.setdefault(name, image)

    def _resolve(self, name: str) -> Path:
        path = (self._directory / name).resolve()
        if not _NAME.fullmatch(name) or not path.is_relative_to(self._directory):
            raise InputValidationError(
                "Reference names are plain file names inside the references folder.",
                details={"reference": name},
            )
        if not path.is_file():
            raise InputValidationError(
                f"Reference image '{name}' does not exist.", details={"reference": name}
            )
        return path
