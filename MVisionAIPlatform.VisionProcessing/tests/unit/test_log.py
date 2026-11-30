import json
import logging
import sys

from vision_processing.log import (
    JsonFormatter,
    RequestContextFilter,
    TextFormatter,
    bind_request_context,
    reset_request_context,
)


def _record(message: str, **extra: object) -> logging.LogRecord:
    record = logging.LogRecord("test.logger", logging.INFO, __file__, 1, message, None, None)
    for key, value in extra.items():
        setattr(record, key, value)
    RequestContextFilter().filter(record)
    return record


def test_json_formatter_includes_bound_request_context_and_extra_fields() -> None:
    tokens = bind_request_context("req-1", "corr-1")
    try:
        record = _record("processed", duration_ms=12.5)
    finally:
        reset_request_context(tokens)

    entry = json.loads(JsonFormatter().format(record))

    assert entry["message"] == "processed"
    assert entry["level"] == "INFO"
    assert entry["request_id"] == "req-1"
    assert entry["correlation_id"] == "corr-1"
    assert entry["duration_ms"] == 12.5
    assert "args" not in entry


def test_extra_fields_cannot_overwrite_core_fields() -> None:
    entry = json.loads(JsonFormatter().format(_record("real", level="FAKE", logger="fake")))

    assert entry["level"] == "INFO"
    assert entry["logger"] == "test.logger"


def test_text_formatter_appends_extra_fields() -> None:
    output = TextFormatter().format(_record("request completed", status_code=200, path="/x"))

    assert output.endswith("request completed status_code=200 path=/x")


def test_uvicorn_color_message_is_dropped() -> None:
    entry = json.loads(JsonFormatter().format(_record("ready", color_message="\x1b[36mready")))

    assert "color_message" not in entry


def test_request_context_is_empty_outside_a_request() -> None:
    entry = json.loads(JsonFormatter().format(_record("startup")))

    assert entry["request_id"] is None
    assert entry["correlation_id"] is None


def test_multiline_message_stays_on_one_json_line() -> None:
    output = JsonFormatter().format(_record("line one\nline two"))

    assert "\n" not in output
    assert json.loads(output)["message"] == "line one\nline two"


def test_exception_is_serialized() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        record = _record("failed")
        record.exc_info = sys.exc_info()

    entry = json.loads(JsonFormatter().format(record))

    assert "ValueError: boom" in entry["exception"]
