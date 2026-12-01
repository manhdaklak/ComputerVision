"""Maps exceptions to RFC 7807 ``application/problem+json`` responses.

Every problem body carries a stable ``code`` and the ``request_id`` so the C# caller can
branch on the error and trace it in the engine logs.
"""

import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

from vision_processing.api.middleware import CORRELATION_ID_HEADER, REQUEST_ID_HEADER
from vision_processing.errors import (
    ConfigurationError,
    EngineError,
    ImageError,
    ImageTooLargeError,
    InputValidationError,
    ModelError,
    NotFoundError,
    OperationError,
    ProcessingTimeoutError,
    ResourceBusyError,
)

PROBLEM_CONTENT_TYPE = "application/problem+json"
SERVER_ERROR_DETAIL = "The request could not be processed."

STATUS_BY_ERROR: dict[type[EngineError], HTTPStatus] = {
    InputValidationError: HTTPStatus.UNPROCESSABLE_CONTENT,
    NotFoundError: HTTPStatus.NOT_FOUND,
    ImageError: HTTPStatus.UNPROCESSABLE_CONTENT,
    ImageTooLargeError: HTTPStatus.CONTENT_TOO_LARGE,
    OperationError: HTTPStatus.INTERNAL_SERVER_ERROR,
    ModelError: HTTPStatus.SERVICE_UNAVAILABLE,
    ConfigurationError: HTTPStatus.INTERNAL_SERVER_ERROR,
    ResourceBusyError: HTTPStatus.SERVICE_UNAVAILABLE,
    ProcessingTimeoutError: HTTPStatus.GATEWAY_TIMEOUT,
}

# Statuses that must not carry a body (RFC 9110).
_BODYLESS_STATUSES = frozenset({204, 304})

logger = logging.getLogger(__name__)


def status_for(error: EngineError) -> HTTPStatus:
    for error_type in type(error).__mro__:
        if error_type in STATUS_BY_ERROR:
            return STATUS_BY_ERROR[error_type]
    return HTTPStatus.INTERNAL_SERVER_ERROR


def _id_headers(request: Request) -> dict[str, str]:
    # Responses built by the outermost 500 handler bypass RequestContextMiddleware,
    # so the id headers are set here as well.
    headers = {}
    if request_id := getattr(request.state, "request_id", None):
        headers[REQUEST_ID_HEADER] = request_id
    if correlation_id := getattr(request.state, "correlation_id", None):
        headers[CORRELATION_ID_HEADER] = correlation_id
    return headers


def problem_response(
    request: Request,
    status_code: int,
    code: str,
    detail: str,
    extra: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> Response:
    all_headers = {**(headers or {}), **_id_headers(request)}
    if status_code in _BODYLESS_STATUSES:
        return Response(status_code=status_code, headers=all_headers)
    try:
        title = HTTPStatus(status_code).phrase
    except ValueError:
        title = f"HTTP {status_code}"
    body: dict[str, Any] = {
        "type": "about:blank",
        "title": title,
        "status": status_code,
        "detail": detail,
        "code": code,
        "request_id": getattr(request.state, "request_id", None),
        **(extra or {}),
    }
    return JSONResponse(
        body, status_code=status_code, media_type=PROBLEM_CONTENT_TYPE, headers=all_headers
    )


async def _engine_error(request: Request, exc: EngineError) -> Response:
    status = status_for(exc)
    log_fields = {"code": exc.code, "error_message": exc.message, "error_details": exc.details}
    if isinstance(exc, ResourceBusyError):
        # Expected back-pressure, not a fault: no traceback, and tell the caller when to retry.
        logger.warning("engine busy", extra=log_fields)
        return problem_response(
            request, status, exc.code, exc.message, headers={"Retry-After": "1"}
        )
    if isinstance(exc, ProcessingTimeoutError):
        # Engine-generated context only (step id, operation key), so it is safe to return
        # and tells the caller which step ran out of time.
        logger.warning("processing timeout", extra=log_fields)
        return problem_response(request, status, exc.code, exc.message, {"details": exc.details})
    if status >= HTTPStatus.INTERNAL_SERVER_ERROR:
        logger.error("engine error", exc_info=exc, extra=log_fields)
        # Server-side messages may contain file paths or internals; they stay in the log.
        return problem_response(request, status, exc.code, SERVER_ERROR_DETAIL)
    logger.info("engine error", extra=log_fields)
    extra = {"details": exc.details} if exc.details else None
    return problem_response(request, status, exc.code, exc.message, extra)


async def _request_validation_error(request: Request, exc: RequestValidationError) -> Response:
    # Pydantic errors include the rejected input; it is dropped so request data is not echoed.
    errors = [
        {"loc": list(err.get("loc", ())), "msg": err.get("msg", ""), "type": err.get("type", "")}
        for err in exc.errors()
    ]
    return problem_response(
        request,
        HTTPStatus.UNPROCESSABLE_CONTENT,
        InputValidationError.code,
        "Request validation failed.",
        {"errors": errors},
    )


async def _http_error(request: Request, exc: StarletteHTTPException) -> Response:
    detail = exc.detail if isinstance(exc.detail, str) else "HTTP error."
    return problem_response(
        request, exc.status_code, f"HTTP_{exc.status_code}", detail, headers=exc.headers
    )


async def _unexpected_error(request: Request, exc: Exception) -> Response:
    # Logged by RequestContextMiddleware while the request ids are still bound.
    return problem_response(
        request, HTTPStatus.INTERNAL_SERVER_ERROR, "INTERNAL_ERROR", "An unexpected error occurred."
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(EngineError, _engine_error)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, _request_validation_error)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, _http_error)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, _unexpected_error)
