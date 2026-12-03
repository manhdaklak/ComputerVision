"""Model descriptions read from ``config/models/*.yaml``.

Models are trained outside the engine (PyTorch, RF-DETR, anomalib...) and exported to
ONNX; the spec tells the engine how to feed the network and how to read its output.
"""

from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

_NAME = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
UNREPORTED_PREFIX = "__"
"""Labels starting with this (e.g. ``__background__``) name channels never reported."""


class ModelTask(StrEnum):
    DETECT = "detect"


class OutputFormat(StrEnum):
    YOLO = "yolo"
    """One tensor [1, 4 + classes, N]: cx, cy, w, h in input pixels, then class scores
    (already sigmoid). Needs NMS. Produced by YOLOv8/YOLO11-style exporters."""
    DETR = "detr"
    """Two tensors: boxes [1, N, 4] as normalised cx, cy, w, h, and class logits
    [1, N, classes] (sigmoid applied here). No NMS. RF-DETR-style exporters; check the
    exported model's outputs against this before use."""


class InputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    width: int = Field(gt=0, le=4096)
    height: int = Field(gt=0, le=4096)
    color: str = Field(default="rgb", pattern="^(rgb|bgr)$")
    letterbox: bool = Field(
        default=True, description="Keep aspect ratio and pad; otherwise stretch."
    )
    pad_value: int = Field(default=114, ge=0, le=255)
    scale: float = Field(default=1 / 255, gt=0, description="Pixel multiplier before mean/std.")
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)


class DetrOutputNames(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    boxes: str
    logits: str


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=_NAME)
    version: int = Field(default=1, ge=1)
    task: ModelTask = ModelTask.DETECT
    path: Path = Field(description="ONNX file, relative to the spec file's folder.")
    sha256: str | None = Field(
        default=None,
        pattern="^[0-9a-f]{64}$",
        description="Checked at load so a swapped file cannot change results silently.",
    )
    input: InputSpec
    output_format: OutputFormat
    outputs: DetrOutputNames | None = Field(
        default=None,
        description="DETR output tensor names; required when shapes cannot tell boxes from "
        "logits (e.g. exactly 4 labels).",
    )
    labels: list[str] = Field(
        min_length=1,
        description="One per class channel of the model, in order. Channels that are not "
        "classes, such as the extra no-object channel of RF-DETR, get a label starting with "
        "'__' (e.g. '__background__') and are never reported.",
    )

    @model_validator(mode="after")
    def _has_a_class(self) -> Self:
        if not self.reported_channels:
            raise ValueError("every label starts with '__'; the model would report nothing")
        return self

    @property
    def reported_channels(self) -> set[int]:
        return {
            index
            for index, label in enumerate(self.labels)
            if not label.startswith(UNREPORTED_PREFIX)
        }

    @property
    def key(self) -> str:
        return f"{self.id}@{self.version}"
