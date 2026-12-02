"""Version 1 of the processing API. Handlers only translate HTTP to service calls."""

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, Request, Response, UploadFile
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from vision_processing.contracts import (
    OperationInfo,
    PipelineSummary,
    ProcessRequest,
    ProcessResponse,
)
from vision_processing.errors import ImageTooLargeError, InputValidationError, ResourceBusyError
from vision_processing.null_input import NULL_MEANS_DEFAULT
from vision_processing.pipeline import PipelineDefinition
from vision_processing.service import ProcessingService

_PROBLEM_DESCRIPTIONS = {
    404: "Pipeline not found (NOT_FOUND).",
    411: "Content-Length header missing (HTTP_411).",
    413: "Request or image too large (IMAGE_TOO_LARGE).",
    422: "Invalid request, parameters or image (REQUEST_INVALID, IMAGE_INVALID, "
    "IMAGE_QUALITY, TRAY_NOT_FOUND).",
    500: "Processing failed (OPERATION_FAILED, INTERNAL_ERROR).",
    503: "Engine busy or model unavailable (BUSY, MODEL_UNAVAILABLE).",
    504: "Time budget exceeded (TIMEOUT).",
}


def _problems(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI entries for the error statuses a route can actually return."""
    return {
        status: {
            "description": _PROBLEM_DESCRIPTIONS[status],
            "content": {
                "application/problem+json": {
                    "schema": {"$ref": "#/components/schemas/ProblemDetails"}
                }
            },
        }
        for status in statuses
    }


router = APIRouter(prefix="/v1", tags=["v1"], responses=_problems(500))


def _service(request: Request) -> ProcessingService:
    service: ProcessingService = request.app.state.service
    return service


@router.post(
    "/process",
    operation_id="process",
    response_model=ProcessResponse,
    responses=_problems(404, 411, 413, 422, 503, 504),
)
async def process(
    request: Request,
    image: Annotated[UploadFile, File(description="PNG, JPEG, BMP or TIFF image.")],
    payload: Annotated[
        str, Form(alias="request", description="ProcessRequest serialised as JSON.")
    ],
) -> Response:
    service = _service(request)
    parsed = _parse_process_request(payload)

    max_bytes = service.limits.max_bytes
    data = await image.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ImageTooLargeError(
            "Image exceeds the maximum size in bytes.", details={"max_bytes": max_bytes}
        )

    limiter: asyncio.Semaphore = request.app.state.limiter
    # Reject instead of queueing so callers see back-pressure (503 + Retry-After) at once.
    if limiter.locked():
        raise ResourceBusyError("The engine is at its concurrency limit; retry shortly.")
    async with limiter:
        # Serialising in the worker thread too: a response with several base64 images can
        # be tens of MB and would otherwise block the event loop (and health checks).
        body = await run_in_threadpool(
            lambda: service.process(
                data,
                parsed,
                request_id=request.state.request_id,
                correlation_id=request.state.correlation_id,
            ).model_dump_json()
        )
    return Response(content=body, media_type="application/json")


@router.get("/operations", operation_id="listOperations")
def list_operations(request: Request) -> list[OperationInfo]:
    return _service(request).list_operations()


@router.get("/pipelines", operation_id="listPipelines")
def list_pipelines(request: Request) -> list[PipelineSummary]:
    return _service(request).list_pipelines()


@router.get("/pipelines/{pipeline_id}", operation_id="getPipeline", responses=_problems(404))
def get_pipeline(request: Request, pipeline_id: str) -> PipelineDefinition:
    return _service(request).catalog.get(pipeline_id).definition


def _parse_process_request(payload: str) -> ProcessRequest:
    try:
        return ProcessRequest.model_validate_json(payload, context=NULL_MEANS_DEFAULT)
    except ValidationError as exc:
        errors = [
            {"loc": list(err["loc"]), "msg": err["msg"], "type": err["type"]}
            for err in exc.errors(include_input=False, include_url=False)
        ]
        raise InputValidationError(
            "The 'request' form field is not a valid ProcessRequest.", details={"errors": errors}
        ) from exc
