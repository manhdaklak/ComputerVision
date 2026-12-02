"""OpenAPI 3.1 -> 3.0 rewriting for C# client generators."""

import pytest

from vision_processing.api.openapi import _downgrade


def schema(node: dict) -> dict:  # type: ignore[type-arg]
    document = {"components": {"schemas": {"Model": node}}}
    _downgrade(document)
    return document["components"]["schemas"]["Model"]


def test_nullable_scalar_ref_and_union() -> None:
    model = schema(
        {
            "properties": {
                "a": {"anyOf": [{"type": "number"}, {"type": "null"}], "title": "A"},
                "b": {"anyOf": [{"$ref": "#/x"}, {"type": "null"}], "description": "B"},
                "c": {"anyOf": [{"type": "integer"}, {"type": "string"}, {"type": "null"}]},
                "d": {"anyOf": [{"type": "null"}]},
            }
        }
    )["properties"]

    assert model["a"] == {"type": "number", "title": "A", "nullable": True}
    assert model["b"] == {"allOf": [{"$ref": "#/x"}], "description": "B", "nullable": True}
    assert model["c"] == {"nullable": True}
    assert model["d"] == {"nullable": True}


def test_ref_with_siblings_keeps_them_through_allof() -> None:
    node = schema({"properties": {"p": {"$ref": "#/x", "description": "kept"}}})

    assert node["properties"]["p"] == {"allOf": [{"$ref": "#/x"}], "description": "kept"}


def test_numeric_bounds_examples_and_const() -> None:
    node = schema(
        {
            "type": "number",
            "exclusiveMinimum": 0,
            "exclusiveMaximum": 1,
            "examples": [0.5, 0.7],
            "properties": {"s": {"type": "string", "const": "ok"}},
        }
    )

    assert node["minimum"] == 0 and node["exclusiveMinimum"] is True
    assert node["maximum"] == 1 and node["exclusiveMaximum"] is True
    assert node["example"] == 0.5 and "examples" not in node
    assert node["properties"]["s"] == {"type": "string", "enum": ["ok"]}


def test_property_names_and_values_are_not_rewritten() -> None:
    node = schema(
        {
            "properties": {"const": {"type": "string"}, "anyOf": {"type": "integer"}},
            "default": {"const": 1, "anyOf": [{"type": "null"}]},
            "example": {"exclusiveMinimum": 3},
        }
    )

    assert node["properties"] == {"const": {"type": "string"}, "anyOf": {"type": "integer"}}
    assert node["default"] == {"const": 1, "anyOf": [{"type": "null"}]}
    assert node["example"] == {"exclusiveMinimum": 3}


@pytest.mark.parametrize(
    "node",
    [{"prefixItems": [{"type": "integer"}]}, {"type": ["string", "null"]}],
)
def test_constructs_without_a_3_0_form_fail_loudly(node: dict) -> None:  # type: ignore[type-arg]
    with pytest.raises(RuntimeError, match=r"OpenAPI 3.0"):
        schema(node)
