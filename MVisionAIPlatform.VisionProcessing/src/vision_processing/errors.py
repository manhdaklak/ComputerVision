"""Engine error hierarchy.

Each class carries a stable ``code`` that external callers (the C# API) can branch on.
HTTP status mapping lives in the API layer so the processing core stays transport-agnostic.
"""

from collections.abc import Mapping
from typing import Any, ClassVar


class EngineError(Exception):
    code: ClassVar[str] = "ENGINE_ERROR"

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = dict(details or {})


class InputValidationError(EngineError):
    """The request or its processing configuration is invalid."""

    code = "REQUEST_INVALID"


class NotFoundError(EngineError):
    """A named resource (pipeline, operation) does not exist."""

    code = "NOT_FOUND"


class ImageError(EngineError):
    """The supplied image cannot be decoded or violates input limits."""

    code = "IMAGE_INVALID"


class ImageTooLargeError(ImageError):
    """The image exceeds the configured byte or pixel limits."""

    code = "IMAGE_TOO_LARGE"


class ImageQualityError(ImageError):
    """The image is too dark, bright, flat or blurred to be measured reliably."""

    code = "IMAGE_QUALITY"


class TrayNotFoundError(ImageError):
    """No tray matching the expected shape is fully visible in the image."""

    code = "TRAY_NOT_FOUND"


class OperationError(EngineError):
    """A processing operation failed while running."""

    code = "OPERATION_FAILED"


class ModelError(EngineError):
    """A model cannot be loaded or run."""

    code = "MODEL_UNAVAILABLE"


class ConfigurationError(EngineError):
    """Server-side configuration is broken; not the caller's fault."""

    code = "CONFIGURATION_INVALID"


class ResourceBusyError(EngineError):
    """The engine is at its concurrency limit."""

    code = "BUSY"


class ProcessingTimeoutError(EngineError):
    """Processing exceeded its time budget."""

    code = "TIMEOUT"
