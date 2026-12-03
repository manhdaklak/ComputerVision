"""Processing use case: request + image bytes in, structured result out.

Kept free of HTTP concerns so the same path serves the API, benchmarks and tests.
"""

import base64
import logging
import time
from collections.abc import Mapping
from typing import Any

import cv2

from vision_processing.contracts import (
    BoundingBoxResult,
    CountResult,
    EncodedImage,
    ImageInfo,
    ObjectResult,
    OperationInfo,
    PipelineInfo,
    PipelineSummary,
    PointResult,
    PortInfo,
    ProcessRequest,
    ProcessResponse,
    StepResult,
    Timing,
)
from vision_processing.errors import InputValidationError, OperationError
from vision_processing.imaging.decode import ImageLimits, decode_image
from vision_processing.imaging.frame import ColorSpace, ImageFrame
from vision_processing.objects import ObjectSet
from vision_processing.operations.base import ExecutionContext, PortKind
from vision_processing.operations.preprocess import convert_color
from vision_processing.operations.registry import OperationRegistry, default_registry
from vision_processing.pipeline import (
    CompiledPipeline,
    PipelineCatalog,
    apply_overrides,
    compile_pipeline,
    run_pipeline,
)
from vision_processing.runtime.references import ReferenceStore
from vision_processing.runtime.store import ModelStore
from vision_processing.settings import Settings

logger = logging.getLogger(__name__)


class ProcessingService:
    def __init__(
        self,
        registry: OperationRegistry,
        catalog: PipelineCatalog,
        limits: ImageLimits,
        timeout_seconds: float,
        allow_inline_pipelines: bool = True,
        models: ModelStore | None = None,
        references: ReferenceStore | None = None,
    ) -> None:
        self.registry = registry
        self.catalog = catalog
        self.limits = limits
        self.timeout_seconds = timeout_seconds
        self.allow_inline_pipelines = allow_inline_pipelines
        self.models = models
        self.context = ExecutionContext(
            models=models, references=references, max_output_pixels=limits.max_pixels
        )
        self._model_ids = models.model_ids if models is not None else frozenset()

    def process(
        self, data: bytes, request: ProcessRequest, *, request_id: str, correlation_id: str
    ) -> ProcessResponse:
        started = time.perf_counter()
        deadline = time.monotonic() + self.timeout_seconds
        # Everything that can be validated without pixels is checked before decoding.
        pipeline, info = self._resolve_pipeline(request)
        self._check_return_slots(pipeline, request.options.return_images)

        decoded = decode_image(data, self.limits)
        decode_ms = _elapsed_ms(started)

        run = run_pipeline(pipeline, decoded.frame, deadline=deadline, context=self.context)
        images = [_encode(slot, run.slots[slot]) for slot in request.options.return_images]
        counts, objects = _collect_objects(
            pipeline, run.slots, include_polygons=request.options.include_polygons
        )

        meta = decoded.metadata
        response = ProcessResponse(
            request_id=request_id,
            correlation_id=correlation_id,
            image=ImageInfo(
                format=meta.format,
                width=meta.width,
                height=meta.height,
                channels=meta.channels,
                size_bytes=meta.size_bytes,
            ),
            pipeline=info,
            steps=[
                StepResult(
                    id=step.id,
                    index=step.index,
                    operation=step.operation,
                    duration_ms=step.duration_ms,
                )
                for step in run.steps
            ],
            timing=Timing(
                decode_ms=decode_ms, pipeline_ms=run.duration_ms, total_ms=_elapsed_ms(started)
            ),
            counts=counts,
            objects=objects,
            images=images,
        )
        logger.info(
            "processing completed",
            extra={
                "pipeline_id": info.id,
                "pipeline_version": info.version,
                "pipeline_source": info.source,
                "steps": len(run.steps),
                "image_width": meta.width,
                "image_height": meta.height,
                "counts": {count.slot: count.value for count in counts},
                "total_ms": response.timing.total_ms,
            },
        )
        return response

    def list_operations(self) -> list[OperationInfo]:
        return [
            OperationInfo(
                key=spec.key,
                name=spec.name,
                version=spec.version,
                category=spec.category,
                description=spec.description,
                inputs=[PortInfo(name=p.name, kind=str(p.kind)) for p in spec.inputs],
                outputs=[PortInfo(name=p.name, kind=str(p.kind)) for p in spec.outputs],
                params_schema=spec.params_model.model_json_schema(),
            )
            for spec in self.registry
        ]

    def list_pipelines(self) -> list[PipelineSummary]:
        return [
            PipelineSummary(
                id=entry.definition.id,
                version=entry.definition.version,
                description=entry.definition.description,
                steps=len(entry.definition.steps),
            )
            for entry in self.catalog
        ]

    def check_request(self, request: ProcessRequest) -> None:
        """Resolve and compile the request's pipeline, with overrides, without an image.

        Lets batch tools fail once on a bad pipeline id or override instead of on every
        image.
        """
        self._resolve_pipeline(request)

    def _resolve_pipeline(self, request: ProcessRequest) -> tuple[CompiledPipeline, PipelineInfo]:
        if request.pipeline_id is not None:
            entry = self.catalog.get(request.pipeline_id)
            compiled = (
                compile_pipeline(
                    apply_overrides(entry.definition, request.overrides),
                    self.registry,
                    require_pinned_versions=True,
                    model_ids=self._model_ids,
                )
                if request.overrides
                else entry.compiled
            )
            source = "catalog"
        else:
            assert request.pipeline is not None  # guaranteed by ProcessRequest validation
            if not self.allow_inline_pipelines:
                raise InputValidationError(
                    "Inline pipelines are disabled on this engine; use a catalog pipeline_id."
                )
            compiled = compile_pipeline(
                apply_overrides(request.pipeline, request.overrides),
                self.registry,
                model_ids=self._model_ids,
            )
            source = "inline"
        info = PipelineInfo(
            id=compiled.id,
            version=compiled.version,
            source=source,
            overridden=bool(request.overrides),
        )
        return compiled, info

    @staticmethod
    def _check_return_slots(pipeline: CompiledPipeline, slots: list[str]) -> None:
        invalid = [slot for slot in slots if pipeline.slots.get(slot) is not PortKind.IMAGE]
        if invalid:
            raise InputValidationError(
                "Requested images are not image slots of the pipeline.",
                details={
                    "invalid_slots": invalid,
                    "image_slots": sorted(
                        name for name, kind in pipeline.slots.items() if kind is PortKind.IMAGE
                    ),
                },
            )


def build_service(settings: Settings) -> ProcessingService:
    """Wire the service from settings; invalid pipeline files raise ConfigurationError."""
    registry = default_registry()
    models = ModelStore.load(settings.models_dir, settings.onnx_providers)
    return ProcessingService(
        registry=registry,
        catalog=PipelineCatalog.load(settings.pipelines_dir, registry, models.model_ids),
        models=models,
        references=ReferenceStore(settings.references_dir),
        limits=ImageLimits(
            max_bytes=settings.max_image_bytes, max_pixels=settings.max_image_pixels
        ),
        timeout_seconds=settings.processing_timeout_seconds,
        allow_inline_pipelines=settings.allow_inline_pipelines,
    )


def _collect_objects(
    pipeline: CompiledPipeline, slots: Mapping[str, Any], *, include_polygons: bool
) -> tuple[list[CountResult], list[ObjectResult]]:
    """Report every object slot in the final pipeline state, slots in name order."""
    counts: list[CountResult] = []
    objects: list[ObjectResult] = []
    for slot in sorted(name for name, kind in pipeline.slots.items() if kind is PortKind.OBJECTS):
        found: ObjectSet = slots[slot]
        counts.append(
            CountResult(slot=slot, label=found.label, value=found.count, method=found.method)
        )
        for obj in found.objects:
            objects.append(
                ObjectResult(
                    id=len(objects) + 1,
                    slot=slot,
                    label=obj.label,
                    kind=obj.kind,
                    confidence=obj.confidence,
                    bbox=BoundingBoxResult(
                        x=obj.bbox.x, y=obj.bbox.y, width=obj.bbox.width, height=obj.bbox.height
                    ),
                    centroid=PointResult(x=obj.centroid[0], y=obj.centroid[1]),
                    area=obj.area,
                    polygon=[PointResult(x=x, y=y) for x, y in obj.polygon]
                    if include_polygons
                    else None,
                    attributes=dict(obj.attributes),
                )
            )
    return counts, objects


def _encode(slot: str, frame: ImageFrame) -> EncodedImage:
    # HSV/LAB bytes are meaningless as a picture, so they are shown as BGR.
    if frame.color not in (ColorSpace.GRAY, ColorSpace.BGR):
        frame = convert_color(frame, ColorSpace.BGR)
    ok, buffer = cv2.imencode(".png", frame.data)
    if not ok:
        raise OperationError(f"Encoding slot '{slot}' as PNG failed.", details={"slot": slot})
    return EncodedImage(
        slot=slot,
        width=frame.width,
        height=frame.height,
        data=base64.b64encode(buffer.tobytes()).decode("ascii"),
    )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
