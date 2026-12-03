"""The model spec written by training/train_rfdetr.py must load and decode in the engine.

Training itself needs PyTorch and is checked by hand (see README); the spec is built from
the exported ONNX graph alone, so it is tested here on a constant model of the same shape.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from onnx_fixtures import write_constant_model
from paths import TESTS_DIR
from synthetic import gray_frame

from vision_processing.operations.base import ExecutionContext
from vision_processing.operations.detection import detect_onnx
from vision_processing.runtime import ModelStore

sys.path.insert(0, str(TESTS_DIR.parent / "training"))
import train_rfdetr  # training/ is a script folder, not a package


def rfdetr_like(path: Path, logits: np.ndarray) -> None:
    boxes = np.array([[[0.25, 0.5, 0.25, 0.25], [0.75, 0.5, 0.5, 0.25]]])
    write_constant_model(path, {"dets": boxes, "labels": logits}, input_size=(64, 96))


def test_spec_describes_the_exported_model_and_loads_in_the_engine(tmp_path: Path) -> None:
    model = tmp_path / "parts.onnx"
    # bolt .95 / screw .88; the last channel is RF-DETR's no-object channel.
    rfdetr_like(model, np.array([[[3.0, -3.0, 5.0], [-3.0, 2.0, 5.0]]]))

    spec = train_rfdetr.model_spec(model, "parts", 2, ["bolt", "screw"])
    train_rfdetr.write_spec(spec, tmp_path)

    assert spec["labels"] == ["bolt", "screw", "__background__"]
    assert (spec["input"]["width"], spec["input"]["height"]) == (96, 64)
    assert (spec["version"], spec["output_format"]) == (2, "detr")
    store = ModelStore.load(tmp_path, ["CPUExecutionProvider"])
    frame = gray_frame(np.zeros((64, 96), np.uint8))
    found = detect_onnx.execute(
        {"image": frame}, {"model_id": "parts"}, ExecutionContext(models=store)
    )["objects"]
    assert [o.label for o in found.objects] == ["bolt", "screw"]


def test_classes_come_from_the_train_split_in_id_order(tmp_path: Path) -> None:
    (tmp_path / "train").mkdir()
    categories = [{"id": 1, "name": "screw"}, {"id": 0, "name": "bolt"}]
    (tmp_path / "train" / train_rfdetr.ANNOTATIONS_FILE).write_text(
        json.dumps({"images": [], "annotations": [], "categories": categories}), encoding="utf-8"
    )

    assert train_rfdetr.dataset_classes(tmp_path) == ["bolt", "screw"]


def test_too_few_class_channels_are_rejected(tmp_path: Path) -> None:
    model = tmp_path / "parts.onnx"
    rfdetr_like(model, np.zeros((1, 2, 1)))

    with pytest.raises(ValueError, match="channels"):
        train_rfdetr.model_spec(model, "parts", 1, ["bolt", "screw"])
