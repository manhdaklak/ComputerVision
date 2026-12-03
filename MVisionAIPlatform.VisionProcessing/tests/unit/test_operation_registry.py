from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np
import pytest
from synthetic import gray_frame

from vision_processing.errors import ConfigurationError, InputValidationError, OperationError
from vision_processing.operations import (
    OperationParams,
    OperationRegistry,
    OperationSpec,
    Port,
    PortKind,
    default_registry,
)
from vision_processing.operations.transform import CropParams, crop

EXPECTED_KEYS = {
    "color.convert@1",
    "count.area_estimate@1",
    "count.contours@1",
    "count.distance_peaks@1",
    "defect.rules@1",
    "defect.template_diff@1",
    "quality.check@1",
    "tray.locate@1",
    "tray.pockets@1",
    "detect.onnx@1",
    "enhance.flatten_background@1",
    "enhance.clahe@1",
    "filter.blur@1",
    "filter.denoise@1",
    "filter.sharpen@1",
    "image.crop@1",
    "image.perspective@1",
    "image.resize@1",
    "image.rotate@1",
    "morph.apply@1",
    "objects.filter@1",
    "segment.threshold@1",
}


def _spec(name: str = "test.op", version: int = 1, function: Any = None) -> OperationSpec:
    return OperationSpec(
        name=name,
        version=version,
        category="test",
        description="test",
        params_model=OperationParams,
        inputs=(Port("image", PortKind.IMAGE),),
        outputs=(Port("image", PortKind.IMAGE),),
        function=function or (lambda inputs, params, context: dict(inputs)),
    )


def test_default_registry_contains_all_m1_operations() -> None:
    registry = default_registry()

    assert {spec.key for spec in registry} == EXPECTED_KEYS
    assert len(registry) == len(EXPECTED_KEYS)


def test_every_operation_is_documented_and_has_a_json_schema() -> None:
    for spec in default_registry():
        assert spec.description, spec.key
        assert spec.params_model.model_json_schema()["type"] == "object"


def test_get_returns_latest_version_by_default() -> None:
    registry = OperationRegistry([_spec(version=1), _spec(version=3)])

    assert registry.get("test.op").version == 3
    assert registry.get("test.op", 1).version == 1


def test_unknown_operation_or_version_is_a_caller_error() -> None:
    registry = OperationRegistry([_spec()])

    with pytest.raises(InputValidationError, match="Unknown"):
        registry.get("nope")
    with pytest.raises(InputValidationError) as caught:
        registry.get("test.op", 2)
    assert caught.value.details["available_versions"] == [1]


def test_duplicate_registration_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError):
        OperationRegistry([_spec(), _spec()])


def test_invalid_params_report_errors_without_echoing_input() -> None:
    with pytest.raises(InputValidationError) as caught:
        crop.parse_params({"x": "SENSITIVE-VALUE", "y": 0, "width": 1, "height": 1})

    errors = caught.value.details["errors"]
    assert errors[0]["loc"] == ["x"]
    assert "SENSITIVE-VALUE" not in repr(caught.value.details)


def test_unknown_param_keys_are_rejected() -> None:
    with pytest.raises(InputValidationError):
        crop.parse_params({"x": 0, "y": 0, "width": 1, "height": 1, "colour": "red"})


def test_execute_accepts_parsed_params_of_the_right_type_only() -> None:
    frame = gray_frame(np.zeros((10, 10), dtype=np.uint8))
    params = CropParams(x=0, y=0, width=5, height=5)

    assert crop.execute({"image": frame}, params)["image"].width == 5
    with pytest.raises(TypeError):
        crop.execute({"image": frame}, OperationParams())


def test_missing_or_wrong_input_is_a_caller_error() -> None:
    with pytest.raises(InputValidationError, match="missing inputs"):
        crop.execute({}, {"x": 0, "y": 0, "width": 1, "height": 1})
    with pytest.raises(InputValidationError, match="expects input 'image' to be image"):
        crop.execute({"image": "not a frame"}, {"x": 0, "y": 0, "width": 1, "height": 1})


def test_opencv_failures_become_operation_errors() -> None:
    def broken(inputs: Mapping[str, Any], params: OperationParams, context: Any) -> dict[str, Any]:
        raise cv2.error("simulated OpenCV failure")

    frame = gray_frame(np.zeros((4, 4), dtype=np.uint8))

    with pytest.raises(OperationError) as caught:
        _spec(function=broken).execute({"image": frame})

    assert caught.value.details == {"operation": "test.op@1"}
    assert isinstance(caught.value.__cause__, cv2.error)


@pytest.mark.parametrize("returned", [{}, {"image": "not a frame"}, {"image": None, "extra": 1}])
def test_outputs_not_matching_the_declaration_are_operation_errors(returned: dict) -> None:
    frame = gray_frame(np.zeros((4, 4), dtype=np.uint8))
    spec = _spec(function=lambda inputs, params, context: returned)

    with pytest.raises(OperationError, match="do not match"):
        spec.execute({"image": frame})
