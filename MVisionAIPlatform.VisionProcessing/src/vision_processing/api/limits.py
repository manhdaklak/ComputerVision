"""Rejects oversized request bodies before they are received.

FastAPI parses multipart forms before the handler runs and spools file parts to disk
without a size limit, so the image byte limit must be enforced on Content-Length here.
The ASGI server (h11) enforces that the body does not exceed the declared length.
"""

from http import HTTPStatus

from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.types import ASGIApp, Receive, Scope, Send

from vision_processing.api.errors import problem_response
from vision_processing.errors import ImageTooLargeError

_METHODS_WITH_BODY = frozenset({"POST", "PUT", "PATCH"})


class BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] not in _METHODS_WITH_BODY:
            await self.app(scope, receive, send)
            return

        declared = Headers(scope=scope).get("content-length")
        if declared is None:
            response = problem_response(
                Request(scope),
                HTTPStatus.LENGTH_REQUIRED,
                "HTTP_411",
                "A Content-Length header is required.",
            )
        elif not declared.isdigit() or int(declared) > self.max_body_bytes:
            response = problem_response(
                Request(scope),
                HTTPStatus.CONTENT_TOO_LARGE,
                ImageTooLargeError.code,
                "Request body exceeds the maximum size.",
                {"details": {"max_body_bytes": self.max_body_bytes}},
            )
        else:
            await self.app(scope, receive, send)
            return
        await response(scope, receive, send)
