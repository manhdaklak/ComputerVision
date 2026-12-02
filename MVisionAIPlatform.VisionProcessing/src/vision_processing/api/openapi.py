"""Completes the generated OpenAPI document for client generators (the C# backend).

FastAPI cannot derive two parts of the contract on its own:

- ProcessRequest travels as a JSON part inside a multipart form, so FastAPI only sees a
  string field;
- errors are ProblemDetails written by exception handlers, not declared return types.

The document is then written as OpenAPI 3.0.3. FastAPI emits 3.1, whose nullable form
``anyOf: [X, {type: null}]`` NSwag turns into empty classes; 3.0's ``nullable`` is read
correctly by NSwag and Kiota alike. Only the description changes, not the wire format.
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
            _to_openapi_3_0(schema)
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


def _to_openapi_3_0(schema: dict[str, Any]) -> None:
    schema["openapi"] = "3.0.3"
    _downgrade(schema["paths"])
    _downgrade(schema["components"])


_NULL = {"type": "null"}
# Maps from names to schemas: the names may look like keywords ("const"), the values are
# schemas.
_NAMED_SCHEMAS = frozenset({"properties", "patternProperties", "$defs", "definitions"})
# Literal data, never schemas, even when they contain keyword-like keys.
_DATA = frozenset({"default", "example", "examples", "enum", "const"})


def _downgrade(node: Any) -> None:
    """Rewrite the JSON Schema 2020-12 constructs FastAPI uses into OpenAPI 3.0 form."""
    if isinstance(node, list):
        for item in node:
            _downgrade(item)
        return
    if not isinstance(node, dict):
        return
    for key, value in node.items():
        if key in _DATA:
            continue
        if key in _NAMED_SCHEMAS and isinstance(value, dict):
            for schema in value.values():
                _downgrade(schema)
        else:
            _downgrade(value)
    _rewrite_schema(node)


def _rewrite_schema(node: dict[str, Any]) -> None:
    if "prefixItems" in node or isinstance(node.get("type"), list):
        raise RuntimeError(f"Schema has no OpenAPI 3.0 form generators understand: {node}")
    options = node.get("anyOf")
    if isinstance(options, list) and _NULL in options:
        kept = [option for option in options if option != _NULL]
        del node["anyOf"]
        node["nullable"] = True
        if len(kept) > 1:
            node["anyOf"] = kept
        elif kept:
            node.update({key: value for key, value in kept[0].items() if key not in node})
    # A union of plain scalar types has no form generators understand (NSwag makes an empty
    # class that cannot hold a number); untyped, C# receives a JsonElement instead.
    options = node.get("anyOf")
    if isinstance(options, list) and all(set(option) == {"type"} for option in options):
        del node["anyOf"]
    # 3.0 ignores keywords next to a $ref (description, nullable), so wrap it.
    if "$ref" in node and len(node) > 1:
        node["allOf"] = [{"$ref": node.pop("$ref")}]
    for bound, limit in (("exclusiveMinimum", "minimum"), ("exclusiveMaximum", "maximum")):
        if bound in node and not isinstance(node[bound], bool):
            node[limit] = node[bound]
            node[bound] = True
    if isinstance(node.get("examples"), list):
        examples = node.pop("examples")
        if examples:
            node["example"] = examples[0]
    if "const" in node:
        node["enum"] = [node.pop("const")]
    # Generators recognise a file part only by "format: binary"; with 3.1's
    # contentMediaType they post the image as text.
    if node.get("contentMediaType") == "application/octet-stream":
        del node["contentMediaType"]
        node["format"] = "binary"
