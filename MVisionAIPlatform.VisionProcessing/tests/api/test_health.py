import logging

import pytest
from fastapi.testclient import TestClient

from vision_processing import __version__


@pytest.mark.parametrize("path", ["/health/live", "/health/ready"])
def test_health_endpoints_report_ok(client: TestClient, path: str) -> None:
    response = client.get(path)

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_every_response_carries_a_request_id(client: TestClient) -> None:
    first = client.get("/health/live").headers["X-Request-ID"]
    second = client.get("/health/live").headers["X-Request-ID"]

    assert first and second and first != second


@pytest.mark.parametrize("good_id", ["order-42:step.1", "x" * 128])
def test_valid_correlation_id_is_echoed(client: TestClient, good_id: str) -> None:
    response = client.get("/health/live", headers={"X-Correlation-ID": good_id})

    assert response.headers["X-Correlation-ID"] == good_id


def test_completed_request_is_logged_with_status_and_duration(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    client.get("/health/live")

    [record] = [r for r in caplog.records if r.getMessage() == "request completed"]
    assert (record.method, record.path, record.status_code) == ("GET", "/health/live", 200)
    assert record.duration_ms >= 0


@pytest.mark.parametrize("bad_id", ["has spaces", "x" * 129, "semi;colon"])
def test_unsafe_correlation_id_is_replaced_by_request_id(client: TestClient, bad_id: str) -> None:
    response = client.get("/health/live", headers={"X-Correlation-ID": bad_id})

    assert response.headers["X-Correlation-ID"] == response.headers["X-Request-ID"]
