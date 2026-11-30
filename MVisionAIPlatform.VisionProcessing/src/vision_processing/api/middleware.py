"""ASGI middleware that assigns request/correlation ids and logs request completion."""

import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from vision_processing.log import bind_request_context, reset_request_context

REQUEST_ID_HEADER = "X-Request-ID"
CORRELATION_ID_HEADER = "X-Correlation-ID"

# Caller-supplied ids end up in logs and response headers, so only a safe charset is accepted.
_SAFE_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")

logger = logging.getLogger(__name__)


def accept_correlation_id(value: str | None) -> str | None:
    return value if value is not None and _SAFE_ID.fullmatch(value) else None


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid.uuid4().hex
        correlation_id = (
            accept_correlation_id(Headers(scope=scope).get(CORRELATION_ID_HEADER)) or request_id
        )
        # request.state is backed by scope["state"]; error handlers outside this middleware read it.
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        state["correlation_id"] = correlation_id

        status_code = 500
        started = time.perf_counter()

        async def send_with_ids(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = MutableHeaders(scope=message)
                headers[REQUEST_ID_HEADER] = request_id
                headers[CORRELATION_ID_HEADER] = correlation_id
            await send(message)

        tokens = bind_request_context(request_id, correlation_id)
        try:
            await self.app(scope, receive, send_with_ids)
        except Exception:
            # The 500 handler runs outside this middleware, after the ids are unbound,
            # so the traceback is logged here. uvicorn logs it again without ids.
            logger.exception("unhandled error")
            raise
        finally:
            logger.info(
                "request completed",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "status_code": status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            reset_request_context(tokens)
