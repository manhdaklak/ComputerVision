import asyncio
import base64
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from onnx_fixtures import write_constant_model, write_spec, yolo_output
from paths import TESTS_DIR
from synthetic import encode

from vision_processing.api.app import create_app
from vision_processing.errors import ConfigurationError
from vision_processing.settings import Settings


def scene() -> np.ndarray:
    """200x120 gray image; the 100x60 centre crop holds one bright 20x10 block."""
    image = np.full((120, 200), 30, dtype=np.uint8)
    image[50:60, 80:100] = 220
    return image


def post(client: TestClient, request: dict[str, Any] | str, image: bytes | None = None) -> Any:
    payload = request if isinstance(request, str) else json.dumps(request)
    files = {"image": ("scene.png", image if image is not None else encode(scene()), "image/png")}
    return client.post("/v1/process", data={"request": payload}, files=files)


def decode_returned(body: dict[str, Any], slot: str) -> np.ndarray:
    [item] = [img for img in body["images"] if img["slot"] == slot]
    raw = np.frombuffer(base64.b64decode(item["data"]), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)


def test_catalog_pipeline_returns_structured_result(client: TestClient) -> None:
    response = post(
        client,
        {"pipeline_id": "crop-threshold", "options": {"return_images": ["mask", "image"]}},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert body["status"] == "succeeded"
    assert body["image"] == {
        "format": "PNG",
        "width": 200,
        "height": 120,
        "channels": 1,
        "size_bytes": len(encode(scene())),
    }
    assert body["pipeline"] == {
        "id": "crop-threshold",
        "version": 3,
        "source": "catalog",
        "overridden": False,
    }
    assert [(s["id"], s["operation"]) for s in body["steps"]] == [
        ("roi", "image.crop@1"),
        ("binarize", "segment.threshold@1"),
    ]
    assert body["timing"]["total_ms"] >= body["timing"]["pipeline_ms"]

    expected = np.zeros((60, 100), dtype=np.uint8)
    expected[20:30, 30:50] = 255
    assert np.array_equal(decode_returned(body, "mask"), expected)
    assert np.array_equal(decode_returned(body, "image"), scene()[30:90, 50:150])


def test_inline_pipeline_reports_pinned_versions(client: TestClient) -> None:
    response = post(client, {"pipeline": {"id": "adhoc", "steps": [{"op": "filter.blur"}]}})

    assert response.status_code == 200
    body = response.json()
    assert body["pipeline"] == {
        "id": "adhoc",
        "version": 1,
        "source": "inline",
        "overridden": False,
    }
    assert body["steps"][0]["operation"] == "filter.blur@1"
    assert body["images"] == []


def test_overrides_change_the_result(client: TestClient) -> None:
    response = post(
        client,
        {
            "pipeline_id": "crop-threshold",
            "overrides": {"binarize": {"value": 250}},
            "options": {"return_images": ["mask"]},
        },
    )

    assert response.status_code == 200
    assert decode_returned(response.json(), "mask").max() == 0
    assert response.json()["pipeline"]["overridden"] is True


def test_duplicate_return_images_are_rejected(client: TestClient) -> None:
    response = post(
        client, {"pipeline_id": "crop-threshold", "options": {"return_images": ["mask", "mask"]}}
    )

    assert (response.status_code, response.json()["code"]) == (422, "REQUEST_INVALID")


def test_inline_pipelines_can_be_disabled(settings: Settings) -> None:
    locked = settings.model_copy(update={"allow_inline_pipelines": False})
    client = TestClient(create_app(locked), raise_server_exceptions=False)

    inline = post(client, {"pipeline": {"id": "x", "steps": [{"op": "filter.blur"}]}})
    catalog = post(client, {"pipeline_id": "crop-threshold"})

    assert (inline.status_code, inline.json()["code"]) == (422, "REQUEST_INVALID")
    assert "disabled" in inline.json()["detail"]
    assert catalog.status_code == 200


def test_body_over_limit_is_rejected_before_parsing(settings: Settings) -> None:
    # The limit is max_image_bytes plus 1 MiB of form overhead.
    small = settings.model_copy(update={"max_image_bytes": 1000})
    client = TestClient(create_app(small), raise_server_exceptions=False)
    oversized = b"\0" * (1024 * 1024 + 2000)

    response = post(client, {"pipeline_id": "crop-threshold"}, image=oversized)

    assert response.status_code == 413
    body = response.json()
    assert body["code"] == "IMAGE_TOO_LARGE"
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_body_without_content_length_is_refused(client: TestClient) -> None:
    def chunks():  # type: ignore[no-untyped-def]
        yield b"--x\r\n"

    response = client.post(
        "/v1/process",
        content=chunks(),
        headers={"Content-Type": "multipart/form-data; boundary=x"},
    )

    assert (response.status_code, response.json()["code"]) == (411, "HTTP_411")


@pytest.mark.parametrize(
    ("request_body", "code", "status"),
    [
        ("{not json", "REQUEST_INVALID", 422),
        ({}, "REQUEST_INVALID", 422),
        (
            {"pipeline_id": "crop-threshold", "pipeline": {"id": "x", "steps": [{"op": "a"}]}},
            "REQUEST_INVALID",
            422,
        ),
        ({"pipeline_id": "missing"}, "NOT_FOUND", 404),
        ({"pipeline_id": "crop-threshold", "overrides": {"nope": {}}}, "REQUEST_INVALID", 422),
        (
            {"pipeline_id": "crop-threshold", "overrides": {"binarize": {"value": 999}}},
            "REQUEST_INVALID",
            422,
        ),
        (
            {"pipeline_id": "crop-threshold", "options": {"return_images": ["nope"]}},
            "REQUEST_INVALID",
            422,
        ),
        ({"pipeline": {"id": "x", "steps": [{"op": "no.such.op"}]}}, "REQUEST_INVALID", 422),
    ],
)
def test_invalid_requests_are_rejected(
    client: TestClient, request_body: dict[str, Any] | str, code: str, status: int
) -> None:
    response = post(client, request_body)

    assert response.status_code == status
    assert response.json()["code"] == code


def test_request_errors_do_not_echo_input(client: TestClient) -> None:
    response = post(client, {"pipeline_id": 12345678, "options": {"return_images": "SECRET"}})

    assert response.status_code == 422
    assert "SECRET" not in response.text
    assert "12345678" not in response.text


def test_undecodable_image_is_rejected(client: TestClient) -> None:
    response = post(client, {"pipeline_id": "crop-threshold"}, image=b"garbage")

    assert response.status_code == 422
    assert response.json()["code"] == "IMAGE_INVALID"


def test_runtime_caller_error_names_the_step(client: TestClient) -> None:
    response = post(client, {"pipeline_id": "crop-threshold"}, image=encode(scene()[:50, :50]))

    assert response.status_code == 422
    details = response.json()["details"]
    assert (details["step"], details["operation"]) == ("roi", "image.crop@1")


def test_image_over_byte_limit_is_rejected(settings: Settings) -> None:
    small = settings.model_copy(update={"max_image_bytes": 100})
    client = TestClient(create_app(small), raise_server_exceptions=False)

    response = post(client, {"pipeline_id": "crop-threshold"})

    assert response.status_code == 413
    assert response.json()["code"] == "IMAGE_TOO_LARGE"


def test_busy_engine_answers_503_with_retry_after(app: FastAPI) -> None:
    app.state.limiter = asyncio.Semaphore(0)

    response = post(
        TestClient(app, raise_server_exceptions=False), {"pipeline_id": "crop-threshold"}
    )

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"
    assert response.json()["code"] == "BUSY"


def test_time_budget_exceeded_answers_504(settings: Settings) -> None:
    hurried = settings.model_copy(update={"processing_timeout_seconds": 1e-9})
    client = TestClient(create_app(hurried), raise_server_exceptions=False)

    response = post(client, {"pipeline_id": "crop-threshold"})

    assert response.status_code == 504
    body = response.json()
    assert body["code"] == "TIMEOUT"
    assert (body["details"]["step"], body["details"]["completed_steps"]) == ("roi", 0)


def test_operations_endpoint_describes_ports_and_params(client: TestClient) -> None:
    operations = {op["key"]: op for op in client.get("/v1/operations").json()}

    crop = operations["image.crop@1"]
    assert crop["inputs"] == [{"name": "image", "kind": "image"}]
    assert set(crop["params_schema"]["required"]) == {"x", "y", "width", "height"}
    assert len(operations) == 22


def test_pipeline_endpoints(client: TestClient) -> None:
    assert client.get("/v1/pipelines").json() == [
        {
            "id": "crop-threshold",
            "version": 3,
            "description": "Test pipeline with a named intermediate slot.",
            "steps": 2,
        }
    ]
    definition = client.get("/v1/pipelines/crop-threshold").json()
    assert definition["steps"][0]["op"] == "image.crop@1"
    missing = client.get("/v1/pipelines/missing")
    assert (missing.status_code, missing.json()["code"]) == (404, "NOT_FOUND")


def test_openapi_documents_the_process_contract(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()

    components = schema["components"]["schemas"]
    assert "/v1/process" in schema["paths"]
    assert {"ProcessResponse", "ProcessRequest", "ProblemDetails"} <= set(components)
    assert "HTTPValidationError" not in components

    errors = schema["paths"]["/v1/process"]["post"]["responses"]["422"]["content"]
    assert errors["application/problem+json"]["schema"]["$ref"].endswith("/ProblemDetails")

    # Every reference must resolve, or client generators fail.
    refs = re.findall(r'"\$ref": "#/components/schemas/([^"]+)"', json.dumps(schema))
    assert set(refs) <= set(components)


def test_openapi_types_the_request_part_and_names_operations(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    multipart = paths["/v1/process"]["post"]["requestBody"]["content"]["multipart/form-data"]

    assert multipart["schema"]["$ref"].endswith("/ProcessForm")
    form = schema["components"]["schemas"]["ProcessForm"]
    assert form["properties"]["request"]["allOf"][0]["$ref"].endswith("/ProcessRequest")
    # NSwag and Kiota only treat "format: binary" as a file; with the OpenAPI 3.1
    # "contentMediaType" alone they generate a string parameter and post the image as text.
    assert form["properties"]["image"]["format"] == "binary"
    assert multipart["encoding"]["request"]["contentType"] == "application/json"
    assert not any(name.startswith("Body_") for name in schema["components"]["schemas"])

    operation_ids = {
        path: method_spec["operationId"]
        for path, methods in paths.items()
        if path.startswith("/v1/")
        for method_spec in methods.values()
    }
    assert operation_ids == {
        "/v1/process": "process",
        "/v1/operations": "listOperations",
        "/v1/pipelines": "listPipelines",
        "/v1/pipelines/{pipeline_id}": "getPipeline",
    }
    # Only errors a route can return are declared.
    assert "404" not in paths["/v1/operations"]["get"]["responses"]
    assert "413" in paths["/v1/process"]["post"]["responses"]


def test_invalid_pipeline_directory_stops_startup(settings: Settings) -> None:
    broken = settings.model_copy(update={"pipelines_dir": TESTS_DIR / "no-such-dir"})

    with pytest.raises(ConfigurationError):
        create_app(broken)


def _detection_client(settings: Settings, tmp_path: Path) -> TestClient:
    models = tmp_path / "models"
    models.mkdir()
    model = models / "parts.onnx"
    write_constant_model(model, {"output0": yolo_output([(16, 32, 8, 8, 0.9, 0.1)])})
    write_spec(models, model)
    return TestClient(
        create_app(settings.model_copy(update={"models_dir": models})),
        raise_server_exceptions=False,
    )


DETECT_PIPELINE = {
    "id": "detect",
    "steps": [{"op": "detect.onnx", "params": {"model_id": "parts"}}],
}


def test_detection_through_the_api(settings: Settings, tmp_path: Path) -> None:
    client = _detection_client(settings, tmp_path)

    response = post(
        client, {"pipeline": DETECT_PIPELINE}, image=encode(np.zeros((64, 128), np.uint8))
    )

    assert response.status_code == 200
    body = response.json()
    assert body["counts"] == [
        {"slot": "objects", "label": "*", "value": 1, "method": "detect.onnx@1"}
    ]
    [obj] = body["objects"]
    assert (obj["label"], obj["confidence"]) == ("part", 0.9)
    assert obj["bbox"] == {"x": 24.0, "y": 24.0, "width": 16.0, "height": 16.0}


def test_broken_model_is_a_server_configuration_error(settings: Settings, tmp_path: Path) -> None:
    # Permanent: answering 503 would invite clients to retry in vain.
    client = _detection_client(settings, tmp_path)
    (tmp_path / "models" / "parts.onnx").write_bytes(b"not a model")

    response = post(client, {"pipeline": DETECT_PIPELINE})

    assert response.status_code == 500
    assert response.json()["code"] == "CONFIGURATION_INVALID"


def _schema_nodes(node):  # type: ignore[no-untyped-def]
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _schema_nodes(value)
    elif isinstance(node, list):
        for value in node:
            yield from _schema_nodes(value)


def test_openapi_is_3_0_so_csharp_generators_keep_nullable_types(client: TestClient) -> None:
    # NSwag turns OpenAPI 3.1 "anyOf: [X, null]" into empty classes, losing the field types.
    schema = client.get("/openapi.json").json()
    components = schema["components"]["schemas"]

    assert schema["openapi"] == "3.0.3"
    for node in _schema_nodes(schema):
        assert node.get("type") != "null"
        assert "const" not in node
        assert not any(
            isinstance(option, dict) and option.get("type") == "null"
            for option in node.get("anyOf", [])
        )
    confidence = components["ObjectResult"]["properties"]["confidence"]
    assert confidence["type"] == "number"
    assert confidence["nullable"] is True
    pipeline = components["ProcessRequest"]["properties"]["pipeline"]
    assert pipeline["allOf"][0]["$ref"].endswith("/PipelineDefinition")
    assert pipeline["nullable"] is True
    assert "pipeline_id" not in components["ProcessRequest"].get("required", [])


def test_openapi_leaves_scalar_unions_untyped(client: TestClient) -> None:
    # NSwag makes "anyOf: [number, string, ...]" an empty class that cannot hold a number,
    # so every response with attributes would fail to deserialise in C#.
    schema = client.get("/openapi.json").json()
    attributes = schema["components"]["schemas"]["ObjectResult"]["properties"]["attributes"]

    assert attributes["additionalProperties"] == {}


def test_null_means_default_as_generated_csharp_clients_send_it(client: TestClient) -> None:
    # NSwag-generated clients serialise every unset property as null.
    step = {"op": "filter.blur", "id": None, "params": None, "inputs": None, "outputs": None}
    request = {
        "pipeline_id": None,
        "pipeline": {"id": "adhoc", "version": None, "description": None, "steps": [step]},
        "overrides": None,
        "options": {"return_images": None, "include_polygons": None},
    }

    response = post(client, request)

    assert response.status_code == 200, response.text
    assert response.json()["steps"][0]["operation"] == "filter.blur@1"


@pytest.mark.parametrize(
    "request_body",
    [
        {"pipeline": {"id": None, "steps": [{"op": "filter.blur"}]}},
        {"pipeline": {"id": "adhoc", "steps": None}},
        {"pipeline_id": "crop-threshold", "unknown": None},
        {"pipeline_id": None, "pipeline": None},
    ],
)
def test_null_does_not_satisfy_required_or_unknown_fields(
    client: TestClient, request_body: dict[str, Any]
) -> None:
    assert post(client, request_body).status_code == 422


def test_null_options_mean_defaults(client: TestClient) -> None:
    response = post(client, {"pipeline_id": "crop-threshold", "options": None, "overrides": None})

    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("step", "code", "detail_key"),
    [
        ({"op": "quality.check"}, "IMAGE_QUALITY", "metrics"),
        ({"op": "tray.locate"}, "TRAY_NOT_FOUND", "reason"),
    ],
)
def test_tray_inspection_errors_are_caller_errors_with_details(
    client: TestClient, step: dict[str, Any], code: str, detail_key: str
) -> None:
    flat = np.full((300, 400), 120, dtype=np.uint8)

    response = post(client, {"pipeline": {"id": "adhoc", "steps": [step]}}, encode(flat))

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == code
    assert detail_key in body["details"]


def test_pocket_states_through_the_api(client: TestClient) -> None:
    # scene(): a bright block in the left half of the image, nothing in the right half.
    pipeline = {
        "id": "pockets",
        "steps": [
            {"op": "segment.threshold", "outputs": {"image": "mask"}},
            {
                "op": "tray.pockets",
                "params": {
                    "rows": 1,
                    "cols": 2,
                    "pocket_size": 1.0,
                    "min_fill": 0.01,
                    "min_part_area": 0.01,
                },
            },
        ],
    }

    response = post(client, {"pipeline": pipeline})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["counts"] == [
        {"slot": "objects", "label": "pocket", "value": 1, "method": "tray.pockets@1"}
    ]
    assert [(o["kind"], o["label"]) for o in body["objects"]] == [
        ("pocket", "filled"),
        ("pocket", "empty"),
    ]
    assert body["objects"][0]["attributes"] == {"row": 0, "col": 0, "fill": 0.0167, "parts": 1}
