"""Request and response contracts shared by the service and the HTTP API.

These models are the integration surface for the C# backend (its client is generated from
the OpenAPI document). Evolution rules:

- response changes are additive (new optional fields only); open-ended values such as
  ``status`` are plain strings, not enums, so a new value does not break old clients;
- requests reject unknown fields (typos fail loudly), so the engine is upgraded before
  the clients that send new fields; null for an optional request field means "not given".
"""

from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vision_processing.null_input import NullMeansDefault
from vision_processing.pipeline.definition import PipelineDefinition


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProcessOptions(_Contract, NullMeansDefault):
    return_images: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Image slots to return as base64 PNG, e.g. ['mask']. A slot holds the "
        "last value written to it; GET /v1/pipelines/{id} shows which step writes where.",
    )

    include_polygons: bool = Field(
        default=False,
        description="Include object outlines; off by default because they can be large.",
    )

    @field_validator("return_images")
    @classmethod
    def _unique(cls, slots: list[str]) -> list[str]:
        if len(set(slots)) != len(slots):
            raise ValueError("slots must be unique")
        return slots


class ProcessRequest(_Contract, NullMeansDefault):
    pipeline_id: str | None = Field(default=None, description="A pipeline from the catalog.")
    pipeline: PipelineDefinition | None = Field(
        default=None, description="An inline pipeline, for experiments and tuning."
    )
    overrides: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Parameter overrides per step id (or step index when the step has no id).",
    )
    options: ProcessOptions = Field(default_factory=ProcessOptions)

    @model_validator(mode="after")
    def _exactly_one_pipeline(self) -> Self:
        if (self.pipeline_id is None) == (self.pipeline is None):
            raise ValueError("Give exactly one of 'pipeline_id' or 'pipeline'.")
        return self


class ImageInfo(_Contract):
    format: str
    width: int
    height: int
    channels: int
    size_bytes: int


class PipelineInfo(_Contract):
    id: str
    version: int
    source: str = Field(description="Known values: 'catalog', 'inline'.")
    overridden: bool = Field(description="True when request overrides changed step params.")


class StepResult(_Contract):
    id: str
    index: int
    operation: str = Field(description="Pinned operation key, e.g. 'image.crop@1'.")
    duration_ms: float


class Timing(_Contract):
    decode_ms: float
    pipeline_ms: float
    total_ms: float


class EncodedImage(_Contract):
    slot: str
    width: int
    height: int
    media_type: str = Field(default="image/png", description="Currently always 'image/png'.")
    data: str = Field(description="Base64-encoded PNG.")


class PointResult(_Contract):
    x: float
    y: float


class BoundingBoxResult(_Contract):
    """Covers whole pixels: x/y index the first pixel, width/height count pixels."""

    x: float
    y: float
    width: float
    height: float


class ObjectResult(_Contract):
    """A found object. Coordinates are pixels of the input image (see ProcessResponse.image)."""

    id: int = Field(description="Unique within the response, in reading order per slot.")
    slot: str = Field(description="Pipeline slot that produced the object.")
    label: str
    kind: str = Field(description="Known values: 'object'. Later also 'defect', 'anomaly'.")
    confidence: float | None = Field(
        default=None, description="Null for traditional methods without a score."
    )
    bbox: BoundingBoxResult
    centroid: PointResult = Field(description="In pixel indices: pixel i is centred on i.")
    area: float = Field(description="Area in input-image pixels, holes excluded.")
    polygon: list[PointResult] | None = Field(
        default=None, description="Outline, when options.include_polygons is true."
    )
    attributes: dict[str, float | int | str | bool] = Field(
        default_factory=dict, description="Method-specific measurements, e.g. circularity."
    )


class CountResult(_Contract):
    slot: str
    label: str
    value: int
    method: str = Field(description="Operation that counted, e.g. 'count.contours@1'.")


class ProcessResponse(_Contract):
    request_id: str
    correlation_id: str
    status: str = Field(
        default="succeeded", description="Known values: 'succeeded'. Errors use ProblemDetails."
    )
    image: ImageInfo = Field(
        description="The decoded input. Coordinates in results refer to this image after "
        "EXIF orientation is applied."
    )
    pipeline: PipelineInfo
    steps: list[StepResult]
    timing: Timing
    # No defaults: always present (possibly empty), so generated clients get non-null lists.
    counts: list[CountResult] = Field(description="One entry per object slot of the pipeline.")
    objects: list[ObjectResult]
    images: list[EncodedImage]


class ProblemDetails(BaseModel):
    """RFC 7807 error body returned with ``application/problem+json``."""

    type: str = "about:blank"
    title: str
    status: int
    detail: str
    code: str = Field(description="Stable error code, e.g. REQUEST_INVALID, NOT_FOUND, BUSY.")
    request_id: str | None
    details: dict[str, Any] | None = Field(
        default=None, description="Context such as the failing step; on 4xx errors and 504."
    )
    errors: list[dict[str, Any]] | None = Field(
        default=None, description="Field errors for request validation failures."
    )


class PortInfo(_Contract):
    name: str
    kind: str


class OperationInfo(_Contract):
    key: str
    name: str
    version: int
    category: str
    description: str
    inputs: list[PortInfo]
    outputs: list[PortInfo]
    params_schema: dict[str, Any]


class PipelineSummary(_Contract):
    id: str
    version: int
    description: str
    steps: int
