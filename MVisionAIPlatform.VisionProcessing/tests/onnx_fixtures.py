"""Tiny ONNX models with fixed outputs, so detection decoding can be checked exactly."""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import yaml
from onnx import TensorProto, helper, numpy_helper


def write_constant_model(
    path: Path, outputs: dict[str, np.ndarray], input_size: tuple[int, int] = (64, 64)
) -> None:
    """Model whose outputs are the given arrays whatever the input (it still reads it)."""
    height, width = input_size
    nodes = [
        helper.make_node("ReduceSum", ["images"], ["total"], keepdims=0),
        helper.make_node("Mul", ["total", "zero"], ["nothing"]),
    ]
    initializers = [numpy_helper.from_array(np.array(0, dtype=np.float32), "zero")]
    graph_outputs = []
    for name, value in outputs.items():
        array = value.astype(np.float32)
        initializers.append(numpy_helper.from_array(array, f"{name}_value"))
        nodes.append(helper.make_node("Add", [f"{name}_value", "nothing"], [name]))
        graph_outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, array.shape))
    graph = helper.make_graph(
        nodes,
        "constant",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, height, width])],
        graph_outputs,
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


def write_spec(directory: Path, model_file: Path, **overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "id": "parts",
        "path": model_file.name,
        "sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "input": {"width": 64, "height": 64},
        "output_format": "yolo",
        "labels": ["part", "screw"],
    }
    spec.update(overrides)
    (directory / f"{spec['id']}.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    return spec


def yolo_output(detections: list[tuple[float, float, float, float, float, float]]) -> np.ndarray:
    """Rows of (cx, cy, w, h, score_class0, score_class1) -> [1, 6, N]."""
    return np.asarray(detections, dtype=np.float32).T[None]
