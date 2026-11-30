import logging

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from vision_processing.errors import (
    ConfigurationError,
    EngineError,
    ImageError,
    ImageTooLargeError,
    InputValidationError,
    ModelError,
    OperationError,
    ProcessingTimeoutError,
    ResourceBusyError,
)
from vision_processing.log import RequestContextFilter


class _UnmappedError(EngineError):
    code = "UNMAPPED"


@pytest.fixture
def error_client(app: FastAPI) -> TestClient:
    def raise_error(kind: str) -> None:
        errors: dict[str, EngineError] = {
            "input": InputValidationError("bad request", details={"field": "pipeline"}),
            "image": ImageError("cannot decode"),
            "too_large": ImageTooLargeError("too many pixels"),
            "operation": OperationError("threshold failed"),
            "model": ModelError("model missing"),
            "config": ConfigurationError("config broken"),
            "busy": ResourceBusyError("busy"),
            "timeout": ProcessingTimeoutError("too slow"),
            "unmapped": _UnmappedError("odd"),
        }
        if kind == "crash":
            raise RuntimeError("secret internal detail")
        raise errors[kind]

    def needs_int(value: int) -> dict[str, int]:
        return {"value": value}

    app.add_api_route("/_test/raise/{kind}", raise_error)
    app.add_api_route("/_test/int", needs_int)
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("kind", "status", "code"),
    [
        ("input", 422, "REQUEST_INVALID"),
        ("image", 422, "IMAGE_INVALID"),
        ("too_large", 413, "IMAGE_TOO_LARGE"),
        ("operation", 500, "OPERATION_FAILED"),
        ("model", 503, "MODEL_UNAVAILABLE"),
        ("config", 500, "CONFIGURATION_INVALID"),
        ("busy", 503, "BUSY"),
        ("timeout", 504, "TIMEOUT"),
        ("unmapped", 500, "UNMAPPED"),
    ],
)
def test_engine_errors_map_to_problem_details(
    error_client: TestClient, kind: str, status: int, code: str
) -> None:
    response = error_client.get(f"/_test/raise/{kind}")

    assert response.status_code == status
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert body["status"] == status
    assert body["code"] == code
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_client_error_message_and_details_are_returned(error_client: TestClient) -> None:
    body = error_client.get("/_test/raise/input").json()

    assert body["detail"] == "bad request"
    assert body["details"] == {"field": "pipeline"}


def test_unexpected_error_hides_internal_message(error_client: TestClient) -> None:
    response = error_client.get("/_test/raise/crash")

    assert response.status_code == 500
    body = response.json()
    assert body["code"] == "INTERNAL_ERROR"
    assert "secret" not in response.text
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_request_validation_error_does_not_echo_input(error_client: TestClient) -> None:
    response = error_client.get("/_test/int", params={"value": "not-a-number-SENSITIVE"})

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "REQUEST_INVALID"
    assert body["errors"][0]["loc"] == ["query", "value"]
    assert "SENSITIVE" not in response.text


@pytest.mark.parametrize("kind", ["operation", "model", "config"])
def test_server_side_engine_errors_hide_message_and_details(
    error_client: TestClient, kind: str
) -> None:
    body = error_client.get(f"/_test/raise/{kind}").json()

    assert body["detail"] == "The request could not be processed."
    assert "details" not in body


def test_unexpected_error_is_logged_with_request_ids(
    error_client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    caplog.handler.addFilter(RequestContextFilter())

    response = error_client.get("/_test/raise/crash", headers={"X-Correlation-ID": "corr-9"})

    [record] = [r for r in caplog.records if r.getMessage() == "unhandled error"]
    assert record.request_id == response.headers["X-Request-ID"]
    assert record.correlation_id == "corr-9"
    assert record.exc_info is not None


def test_method_not_allowed_keeps_allow_header(client: TestClient) -> None:
    response = client.post("/health/live")

    assert response.status_code == 405
    assert response.headers["Allow"] == "GET"
    assert response.json()["code"] == "HTTP_405"


def test_non_standard_http_status_is_preserved(app: FastAPI) -> None:
    def odd() -> None:
        raise HTTPException(status_code=499, detail="client closed")

    app.add_api_route("/_test/odd", odd)
    response = TestClient(app, raise_server_exceptions=False).get("/_test/odd")

    assert response.status_code == 499
    assert response.json()["code"] == "HTTP_499"


def test_not_modified_has_no_body(app: FastAPI) -> None:
    def not_modified() -> None:
        raise HTTPException(status_code=304, headers={"ETag": '"v1"'})

    app.add_api_route("/_test/304", not_modified)
    response = TestClient(app, raise_server_exceptions=False).get("/_test/304")

    assert response.status_code == 304
    assert response.content == b""
    assert response.headers["ETag"] == '"v1"'


def test_unknown_route_returns_problem_details(client: TestClient) -> None:
    response = client.get("/does-not-exist")

    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "HTTP_404"
