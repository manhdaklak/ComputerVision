"""Detection decoding: letterbox, NMS, thresholds and mapping to source coordinates.

The models are constant-output ONNX graphs, so every expected box is computed by hand:
on a 128x64 frame a 64x64 letterbox scales by 0.5 and pads 16 px top and bottom.
"""

import threading
from pathlib import Path

import numpy as np
import pytest
from onnx_fixtures import write_constant_model, write_spec, yolo_output
from synthetic import gray_frame

from vision_processing.errors import ConfigurationError, InputValidationError
from vision_processing.operations import default_registry
from vision_processing.operations.base import ExecutionContext
from vision_processing.operations.detection import detect_onnx, filter_objects
from vision_processing.pipeline import PipelineCatalog, PipelineDefinition, compile_pipeline
from vision_processing.runtime import ModelStore

DETECTIONS = [
    (16, 32, 8, 8, 0.9, 0.1),  # part -> frame box (24, 24, 16, 16)
    (17, 32, 8, 8, 0.8, 0.1),  # same part, lower score: removed by NMS
    (48, 32, 16, 8, 0.1, 0.6),  # screw -> frame box (80, 24, 32, 16)
    (40, 40, 4, 4, 0.1, 0.2),  # below the 0.25 confidence threshold
]


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "models"
    directory.mkdir()
    model = directory / "parts.onnx"
    write_constant_model(model, {"output0": yolo_output(DETECTIONS)})
    write_spec(directory, model)
    return directory


@pytest.fixture
def context(models_dir: Path) -> ExecutionContext:
    return ExecutionContext(models=ModelStore.load(models_dir, ["CPUExecutionProvider"]))


def detect(context: ExecutionContext, frame=None, **params):  # type: ignore[no-untyped-def]
    frame = frame if frame is not None else gray_frame(np.zeros((64, 128), dtype=np.uint8))
    return detect_onnx.execute({"image": frame}, {"model_id": "parts", **params}, context)[
        "objects"
    ]


def test_yolo_boxes_are_letterboxed_back_and_deduplicated(context: ExecutionContext) -> None:
    found = detect(context)

    assert found.count == 2
    part, screw = found.objects
    assert (part.label, part.confidence) == ("part", 0.9)
    assert (part.bbox.x, part.bbox.y, part.bbox.width, part.bbox.height) == (24, 24, 16, 16)
    assert (screw.label, screw.confidence) == ("screw", 0.6)
    assert (screw.bbox.x, screw.bbox.y, screw.bbox.width, screw.bbox.height) == (80, 24, 32, 16)
    assert part.attributes["model"] == "parts@1"


def test_boxes_follow_earlier_crops_to_source_coordinates(context: ExecutionContext) -> None:
    source = gray_frame(np.zeros((80, 160), dtype=np.uint8))
    crop = default_registry().get("image.crop")
    frame = crop.execute({"image": source}, {"x": 10, "y": 5, "width": 128, "height": 64})["image"]

    part = detect(context, frame).objects[0]

    assert (part.bbox.x, part.bbox.y) == (34, 29)


@pytest.mark.parametrize(
    ("params", "labels"),
    [
        ({"confidence": 0.15}, ["part", "screw", "screw"]),
        ({"confidence": 0.7}, ["part"]),
        ({"classes": ["screw"]}, ["screw"]),
        ({"iou": 0.95}, ["part", "part", "screw"]),
        ({"max_detections": 1}, ["part"]),
    ],
)
def test_thresholds_and_filters(context: ExecutionContext, params: dict, labels: list[str]) -> None:
    found = detect(context, **params)

    assert sorted(obj.label for obj in found.objects) == sorted(labels)


def test_filter_objects_counts_one_class(context: ExecutionContext) -> None:
    found = detect(context)

    parts = filter_objects.execute({"objects": found}, {"labels": ["part"]})["objects"]
    confident = filter_objects.execute({"objects": found}, {"min_confidence": 0.7})["objects"]

    assert (parts.count, parts.label) == (1, "part")
    assert confident.count == 1


def test_detr_outputs_are_decoded_without_nms(tmp_path: Path) -> None:
    model = tmp_path / "detr.onnx"
    boxes = np.array([[[0.25, 0.5, 0.25, 0.25], [0.75, 0.5, 0.5, 0.25], [0.5, 0.5, 0.1, 0.1]]])
    logits = np.array([[[3.0, -3.0], [-3.0, 2.0], [-5.0, -5.0]]])  # sigmoid: .95 / .88 / .007
    write_constant_model(model, {"pred_boxes": boxes, "pred_logits": logits})
    write_spec(
        tmp_path,
        model,
        id="detr",
        output_format="detr",
        input={"width": 64, "height": 64, "letterbox": False},
    )
    context = ExecutionContext(models=ModelStore.load(tmp_path, ["CPUExecutionProvider"]))
    frame = gray_frame(np.zeros((64, 128), dtype=np.uint8))  # stretched: x scale 0.5

    found = detect_onnx.execute({"image": frame}, {"model_id": "detr"}, context)["objects"]

    assert [obj.label for obj in found.objects] == ["part", "screw"]
    part, screw = found.objects
    assert (part.bbox.x, part.bbox.y, part.bbox.width, part.bbox.height) == (16, 24, 32, 16)
    assert (screw.bbox.x, screw.bbox.width) == (64, 64)
    assert part.confidence == pytest.approx(0.9526, abs=1e-3)


def test_model_file_must_match_its_checksum(models_dir: Path) -> None:
    (models_dir / "parts.onnx").write_bytes((models_dir / "parts.onnx").read_bytes() + b"x")
    store = ModelStore.load(models_dir, ["CPUExecutionProvider"])

    with pytest.raises(ConfigurationError, match="sha256"):
        store.get("parts")


def test_missing_model_file_is_a_configuration_error(models_dir: Path) -> None:
    (models_dir / "parts.onnx").unlink()

    with pytest.raises(ConfigurationError, match="missing"):
        ModelStore.load(models_dir, ["CPUExecutionProvider"]).get("parts")


def test_input_size_mismatch_is_caught_at_load(tmp_path: Path) -> None:
    model = tmp_path / "parts.onnx"
    write_constant_model(model, {"output0": yolo_output(DETECTIONS)})
    write_spec(tmp_path, model, input={"width": 320, "height": 320})

    with pytest.raises(ConfigurationError, match="expects input"):
        ModelStore.load(tmp_path, ["CPUExecutionProvider"]).get("parts")


def test_output_not_matching_the_label_count_is_a_configuration_error(tmp_path: Path) -> None:
    model = tmp_path / "parts.onnx"
    write_constant_model(model, {"output0": yolo_output(DETECTIONS)})
    write_spec(tmp_path, model, labels=["part", "screw", "nut"])
    context = ExecutionContext(models=ModelStore.load(tmp_path, ["CPUExecutionProvider"]))

    with pytest.raises(ConfigurationError, match="not YOLO-style"):
        detect(context)


def test_unavailable_providers_fall_back_to_cpu(models_dir: Path) -> None:
    store = ModelStore.load(models_dir, ["NoSuchExecutionProvider"])

    assert store.get("parts").providers == ["CPUExecutionProvider"]


def test_concurrent_first_use_loads_one_session(models_dir: Path) -> None:
    store = ModelStore.load(models_dir, ["CPUExecutionProvider"])
    loaded = []
    threads = [threading.Thread(target=lambda: loaded.append(store.get("parts"))) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len({id(model) for model in loaded}) == 1


def test_unknown_model_ids_fail_compilation(models_dir: Path, tmp_path: Path) -> None:
    store = ModelStore.load(models_dir, ["CPUExecutionProvider"])
    definition = PipelineDefinition.model_validate(
        {"id": "x", "steps": [{"op": "detect.onnx", "params": {"model_id": "typo"}}]}
    )

    with pytest.raises(InputValidationError, match="unknown model 'typo'"):
        compile_pipeline(definition, default_registry(), model_ids=store.model_ids)

    pipelines = tmp_path / "pipelines"
    pipelines.mkdir()
    (pipelines / "p.yaml").write_text(
        "id: p\nsteps:\n  - op: detect.onnx@1\n    params: { model_id: typo }\n", "utf-8"
    )
    with pytest.raises(ConfigurationError, match="unknown model"):
        PipelineCatalog.load(pipelines, default_registry(), store.model_ids)


def test_detection_without_a_model_store_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError):
        detect(ExecutionContext())


# --- Regressions from the M5 review ---------------------------------------------------


def _detr_model(tmp_path: Path, labels: list[str], **spec_overrides) -> ExecutionContext:  # type: ignore[no-untyped-def]
    model = tmp_path / "detr.onnx"
    boxes = np.array([[[0.25, 0.5, 0.25, 0.25], [0.75, 0.5, 0.5, 0.25]]])
    logits = np.full((1, 2, len(labels)), -5.0)
    logits[0, 0, 0] = 3.0  # first box: labels[0], p=.95
    logits[0, 1, 2] = 2.0  # second box: labels[2], p=.88
    write_constant_model(model, {"dets": boxes, "labels": logits})
    write_spec(
        tmp_path,
        model,
        id="detr",
        output_format="detr",
        labels=labels,
        input={"width": 64, "height": 64, "letterbox": False},
        **spec_overrides,
    )
    return ExecutionContext(models=ModelStore.load(tmp_path, ["CPUExecutionProvider"]))


def _detr(context: ExecutionContext, **params):  # type: ignore[no-untyped-def]
    frame = gray_frame(np.zeros((64, 128), dtype=np.uint8))
    return detect_onnx.execute({"image": frame}, {"model_id": "detr", **params}, context)["objects"]


def test_detr_with_four_labels_needs_output_names(tmp_path: Path) -> None:
    # Boxes and logits both end in 4: shapes alone cannot tell them apart.
    context = _detr_model(tmp_path, ["a", "b", "c", "d"])

    with pytest.raises(ConfigurationError, match="Cannot tell boxes from logits"):
        _detr(context)


def test_detr_output_names_from_the_spec_are_used(tmp_path: Path) -> None:
    context = _detr_model(
        tmp_path, ["a", "b", "c", "d"], outputs={"boxes": "dets", "logits": "labels"}
    )

    found = _detr(context)

    assert [(o.label, o.confidence) for o in found.objects] == [("a", 0.9526), ("c", 0.8808)]


def test_boxes_inside_the_letterbox_padding_are_dropped(tmp_path: Path) -> None:
    model = tmp_path / "parts.onnx"
    # (3, 3, 6, 6) lies in the top padding (rows 0-15) of a 128x64 frame letterboxed to 64x64.
    write_constant_model(model, {"output0": yolo_output([*DETECTIONS, (3, 3, 6, 6, 0.95, 0.0)])})
    write_spec(tmp_path, model)
    context = ExecutionContext(models=ModelStore.load(tmp_path, ["CPUExecutionProvider"]))

    found = detect(context)

    assert found.count == 2
    assert all(obj.bbox.height >= 1 for obj in found.objects)


def test_class_filter_applies_before_the_top_k_cut(context: ExecutionContext) -> None:
    found = detect(context, classes=["screw"], max_detections=1)

    assert [obj.label for obj in found.objects] == ["screw"]


def test_unknown_class_names_are_rejected(context: ExecutionContext) -> None:
    with pytest.raises(InputValidationError, match="no classes"):
        detect(context, classes=["scerw"])


def test_boxes_follow_an_earlier_resize(context: ExecutionContext) -> None:
    source = gray_frame(np.zeros((128, 256), dtype=np.uint8))
    resize = default_registry().get("image.resize")
    frame = resize.execute({"image": source}, {"scale": 0.5})["image"]

    part = detect(context, frame).objects[0]

    assert (part.bbox.x, part.bbox.y, part.bbox.width, part.bbox.height) == (48, 48, 32, 32)


def test_failed_loads_are_remembered(models_dir: Path) -> None:
    store = ModelStore.load(models_dir, ["CPUExecutionProvider"])
    original = (models_dir / "parts.onnx").read_bytes()
    (models_dir / "parts.onnx").write_bytes(original + b"x")
    with pytest.raises(ConfigurationError):
        store.get("parts")

    (models_dir / "parts.onnx").write_bytes(original)  # fixing the file needs a restart

    with pytest.raises(ConfigurationError, match="sha256"):
        store.get("parts")


def test_background_channels_are_never_reported(tmp_path: Path) -> None:
    # RF-DETR heads carry one more class channel than classes ("no object"); its label
    # starts with "__" so it is skipped rather than reported as an object.
    model = tmp_path / "detr.onnx"
    boxes = np.array([[[0.25, 0.5, 0.25, 0.25], [0.75, 0.5, 0.5, 0.25]]])
    logits = np.array([[[1.0, 4.0], [-5.0, 3.0]]])  # part .73 / .007; background .98 / .95
    write_constant_model(model, {"dets": boxes, "labels": logits})
    write_spec(
        tmp_path,
        model,
        id="detr",
        output_format="detr",
        labels=["part", "__background__"],
        outputs={"boxes": "dets", "logits": "labels"},
        input={"width": 64, "height": 64, "letterbox": False},
    )
    context = ExecutionContext(models=ModelStore.load(tmp_path, ["CPUExecutionProvider"]))
    frame = gray_frame(np.zeros((64, 64), dtype=np.uint8))

    found = detect_onnx.execute({"image": frame}, {"model_id": "detr"}, context)["objects"]

    assert [(o.label, round(o.confidence or 0, 2)) for o in found.objects] == [("part", 0.73)]


def test_only_background_labels_are_rejected(tmp_path: Path) -> None:
    model = tmp_path / "detr.onnx"
    write_constant_model(model, {"dets": np.zeros((1, 1, 4)), "labels": np.zeros((1, 1, 1))})
    write_spec(tmp_path, model, id="detr", output_format="detr", labels=["__background__"])

    with pytest.raises(ConfigurationError):
        ModelStore.load(tmp_path, ["CPUExecutionProvider"])
