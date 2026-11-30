"""Processing operations and their registry."""

from vision_processing.operations.base import OperationParams, OperationSpec, image_operation
from vision_processing.operations.registry import OperationRegistry, default_registry

__all__ = [
    "OperationParams",
    "OperationRegistry",
    "OperationSpec",
    "default_registry",
    "image_operation",
]
