"""Completes the generated OpenAPI document for client generators (the C# backend).

FastAPI cannot derive two parts of the contract on its own:

- ProcessRequest travels as a JSON part inside a multipart form, so FastAPI only sees a
  string field;
- errors are ProblemDetails written by exception handlers, not declared return types.
"""

from typing import Any

from fastapi import FastAPI

from vision_processing.contracts import ProblemDetails, ProcessRequest

_REF = "#/components/schemas/{model}"
_PROCESS_PATH = "/v1/process"
_PROCESS_FORM = "ProcessForm"


def install_contract_schema(app: FastAPI) -> None:
    generate = app.openapi

    def openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            schema = generate()
            _complete(schema)
            app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = openapi  # type: ignore[method-assign]


def _complete(schema: dict[str, Any]) -> None:
    components: dict[str, Any] = schema.setdefault("components", {}).setdefault("schemas", {})

    request_schema = ProcessRequest.model_json_schema(ref_template=_REF)
    for name, definition in request_schema.pop("$defs", {}).items():
        existing = components.setdefault(name, definition)
        # FastAPI's copy may differ cosmetically (e.g. omits "default": null); what matters
        # to generated clients is which fields are required.
        if set(existing.get("required", [])) != set(definition.get("required", [])):
            raise RuntimeError(f"OpenAPI schema '{name}' differs between request and response.")
    components["ProcessRequest"] = request_schema
    components["ProblemDetails"] = ProblemDetails.model_json_schema(ref_template=_REF)

    # FastAPI's default validation error body is never returned; errors use ProblemDetails.
    components.pop("HTTPValidationError", None)
    components.pop("ValidationError", None)
    for methods in schema["paths"].values():
        for operation in methods.values():
            default_422 = operation.get("responses", {}).get("422")
            if default_422 and "application/json" in default_422.get("content", {}):
                default_422["content"] = {
                    "application/problem+json": {
                        "schema": {"$ref": _REF.format(model="ProblemDetails")}
                    }
                }

    multipart = schema["paths"][_PROCESS_PATH]["post"]["requestBody"]["content"][
        "multipart/form-data"
    ]
    generated_name = multipart["schema"]["$ref"].rsplit("/", 1)[-1]
    form = components.pop(generated_name)
    form["title"] = _PROCESS_FORM
    form["properties"]["request"] = {
        "$ref": _REF.format(model="ProcessRequest"),
        "description": "ProcessRequest, sent as a JSON part of the form.",
    }
    components[_PROCESS_FORM] = form
    multipart["schema"] = {"$ref": _REF.format(model=_PROCESS_FORM)}
    multipart["encoding"] = {
        "request": {"contentType": "application/json"},
        "image": {"contentType": "image/png, image/jpeg, image/bmp, image/tiff"},
    }
