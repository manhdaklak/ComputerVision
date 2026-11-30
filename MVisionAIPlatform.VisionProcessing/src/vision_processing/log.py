"""Logging setup with request/correlation identifiers carried through ``contextvars``.

Named ``log`` rather than ``logging`` to avoid confusion with the standard library module.
"""

import json
import logging
import sys
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any

from vision_processing.settings import LogFormat, LogLevel

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
correlation_id_var: ContextVar[str | None] = ContextVar("correlation_id", default=None)

# Attributes every LogRecord has; anything else was passed through ``extra=`` and is emitted.
_STANDARD_ATTRS = frozenset(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message",
    "asctime",
    "request_id",
    "correlation_id",
    # uvicorn duplicates its message with ANSI colour codes under this key.
    "color_message",
}


def bind_request_context(
    request_id: str, correlation_id: str
) -> tuple[Token[str | None], Token[str | None]]:
    return request_id_var.set(request_id), correlation_id_var.set(correlation_id)


def reset_request_context(tokens: tuple[Token[str | None], Token[str | None]]) -> None:
    request_id_var.reset(tokens[0])
    correlation_id_var.reset(tokens[1])


class RequestContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        record.correlation_id = correlation_id_var.get()
        return True


def _extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    return {key: value for key, value in vars(record).items() if key not in _STANDARD_ATTRS}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Extras go first so a caller's extra={"level": ...} cannot overwrite the core fields.
        entry: dict[str, Any] = _extra_fields(record)
        entry.update(
            ts=datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            level=record.levelname,
            logger=record.name,
            message=record.getMessage(),
            request_id=getattr(record, "request_id", None),
            correlation_id=getattr(record, "correlation_id", None),
        )
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Human-readable format that still shows ``extra=`` fields as ``key=value``."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)-8s %(name)s [%(request_id)s] %(message)s")

    def formatMessage(self, record: logging.LogRecord) -> str:
        message = super().formatMessage(record)
        extras = " ".join(f"{key}={value}" for key, value in _extra_fields(record).items())
        return f"{message} {extras}" if extras else message


def configure_logging(level: LogLevel, log_format: LogFormat) -> None:
    """Install a single stderr handler on the root logger, replacing any previous one."""
    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(RequestContextFilter())
    handler.setFormatter(JsonFormatter() if log_format is LogFormat.JSON else TextFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
