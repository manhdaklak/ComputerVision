"""Object detection with ONNX models, and filtering of found objects."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from vision_processing.errors import ConfigurationError, InputValidationError
from vision_processing.imaging.frame import ColorSpace, ImageFrame
from vision_processing.objects import DetectedObject, ObjectSet, object_from_outline, reading_order
from vision_processing.operations.base import (
    ExecutionContext,
    ModelParams,
    OperationParams,
    Port,
    PortKind,
    operation,
)
from vision_processing.operations.preprocess import convert_color
from vision_processing.runtime.model_spec import InputSpec, ModelSpec, OutputFormat

_IMAGE = Port("image", PortKind.IMAGE)
_OBJECTS = Port("objects", PortKind.OBJECTS)
ALL_LABELS = "*"


@dataclass(frozen=True, slots=True)
class _Letterbox:
    scale_x: float
    scale_y: float
    pad_x: float
    pad_y: float

    def to_frame(self, x: NDArray[np.float32], y: NDArray[np.float32]) -> tuple[Any, Any]:
        return (x - self.pad_x) / self.scale_x, (y - self.pad_y) / self.scale_y


@dataclass(frozen=True, slots=True)
class _Detections:
    boxes: NDArray[np.float32]
    """(N, 4) x, y, width, height in network input pixels."""
    scores: NDArray[np.float32]
    class_ids: NDArray[np.int64]


class DetectParams(ModelParams):
    confidence: float = Field(default=0.25, gt=0, le=1, description="Minimum score kept.")
    iou: float = Field(default=0.45, gt=0, le=1, description="NMS overlap threshold.")
    max_detections: int = Field(default=300, ge=1, le=10_000)
    classes: list[str] | None = Field(default=None, description="Keep only these labels.")


@operation(
    "detect.onnx",
    category="detection",
    params=DetectParams,
    inputs=(_IMAGE,),
    outputs=(_OBJECTS,),
)
def detect_onnx(
    inputs: Mapping[str, Any], params: DetectParams, context: ExecutionContext
) -> dict[str, Any]:
    """Detect objects with an ONNX model from config/models (YOLO- or DETR-style output).

    Boxes are mapped back through the letterbox and every earlier crop/resize, so objects
    are reported in source-image coordinates with the model's confidence.
    """
    if context.models is None:
        raise ConfigurationError("No model store is configured for detection.")
    model = context.models.get(params.model_id)
    spec = model.spec
    frame: ImageFrame = inputs["image"]

    allowed = _class_ids(spec, params.classes)
    tensor, letterbox = _prepare(frame, spec.input)
    found = _DECODERS[spec.output_format](model.run(tensor), spec, params, allowed)

    objects: list[DetectedObject] = []
    for (x, y, w, h), score, class_id in zip(
        found.boxes, found.scores, found.class_ids, strict=True
    ):
        label = spec.labels[int(class_id)]
        xs, ys = letterbox.to_frame(np.array([x, x + w]), np.array([y, y + h]))
        xs, ys = xs.clip(0, frame.width), ys.clip(0, frame.height)
        if xs[1] - xs[0] < 1 or ys[1] - ys[0] < 1:
            continue  # box lies in the letterbox padding or outside the image
        corners = np.array(
            [(xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1])], dtype=np.float64
        )
        obj = object_from_outline(
            corners, frame, label=label, edges=True, attributes={"model": spec.key}
        )
        objects.append(replace(obj, confidence=round(float(score), 4)))
    label = ",".join(params.classes) if params.classes else ALL_LABELS
    return {"objects": ObjectSet(reading_order(objects), len(objects), "detect.onnx@1", label)}


def _class_ids(spec: ModelSpec, classes: list[str] | None) -> set[int] | None:
    """Channels that may be reported: the requested classes, never the '__' channels."""
    reported = spec.reported_channels
    if not classes:
        return None if len(reported) == len(spec.labels) else reported
    unknown = sorted(set(classes) - {spec.labels[index] for index in reported})
    if unknown:
        raise InputValidationError(
            f"Model {spec.key} has no classes {unknown}.",
            details={"model": spec.key, "unknown_classes": unknown, "labels": spec.labels},
        )
    return {spec.labels.index(name) for name in classes}


def _prepare(frame: ImageFrame, spec: InputSpec) -> tuple[NDArray[np.float32], _Letterbox]:
    """Resize (letterboxed or stretched), reorder channels, normalise, NCHW batch of one."""
    bgr = convert_color(frame, ColorSpace.BGR).data
    if spec.letterbox:
        ratio = min(spec.width / frame.width, spec.height / frame.height)
        new_w, new_h = max(1, round(frame.width * ratio)), max(1, round(frame.height * ratio))
        pad_x, pad_y = (spec.width - new_w) // 2, (spec.height - new_h) // 2
        canvas = np.full((spec.height, spec.width, 3), spec.pad_value, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = cv2.resize(
            bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR
        )
        letterbox = _Letterbox(new_w / frame.width, new_h / frame.height, pad_x, pad_y)
    else:
        canvas = cv2.resize(bgr, (spec.width, spec.height), interpolation=cv2.INTER_LINEAR)
        letterbox = _Letterbox(spec.width / frame.width, spec.height / frame.height, 0, 0)
    if spec.color == "rgb":
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    pixels = canvas.astype(np.float32) * spec.scale
    pixels = (pixels - np.asarray(spec.mean, np.float32)) / np.asarray(spec.std, np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None]), letterbox


def _decode_yolo(
    outputs: dict[str, NDArray[np.float32]],
    spec: ModelSpec,
    params: DetectParams,
    allowed: set[int] | None,
) -> _Detections:
    raw = next(iter(outputs.values()))
    classes = len(spec.labels)
    if raw.ndim != 3 or raw.shape[1] != 4 + classes:
        raise ConfigurationError(
            f"Model {spec.key} output {list(raw.shape)} is not YOLO-style "
            f"[1, {4 + classes}, N] for {classes} labels.",
            details={"model": spec.key},
        )
    rows = raw[0].T  # (N, 4 + classes)
    class_scores = rows[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(rows)), class_ids]
    keep = scores >= params.confidence
    if allowed is not None:  # before NMS and the top-k cut, so other classes do not crowd out
        keep &= np.isin(class_ids, list(allowed))
    cx, cy, w, h = rows[keep, :4].T
    boxes = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)
    scores, class_ids = scores[keep], class_ids[keep]
    if len(boxes) == 0:
        return _Detections(boxes, scores, class_ids)
    # Class-aware NMS: overlapping boxes of different classes are both kept.
    indices = cv2.dnn.NMSBoxesBatched(
        boxes.tolist(), scores.tolist(), class_ids.tolist(), params.confidence, params.iou
    )
    order = np.asarray(indices, dtype=np.int64).reshape(-1)[: params.max_detections]
    return _Detections(boxes[order], scores[order], class_ids[order])


def _decode_detr(
    outputs: dict[str, NDArray[np.float32]],
    spec: ModelSpec,
    params: DetectParams,
    allowed: set[int] | None,
) -> _Detections:
    boxes_out, logits_out = _detr_tensors(outputs, spec)
    probabilities = 1 / (1 + np.exp(-logits_out[0]))
    if allowed is not None:
        blocked = [index for index in range(probabilities.shape[1]) if index not in allowed]
        probabilities[:, blocked] = 0
    class_ids = probabilities.argmax(axis=1)
    scores = probabilities[np.arange(len(class_ids)), class_ids]
    order = np.argsort(-scores)
    order = order[scores[order] >= params.confidence][: params.max_detections]
    cx, cy, w, h = boxes_out[0][order].T
    width, height = spec.input.width, spec.input.height
    boxes = np.stack(
        [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height], axis=1
    ).astype(np.float32)
    return _Detections(boxes, scores[order], class_ids[order])


def _detr_tensors(
    outputs: dict[str, NDArray[np.float32]], spec: ModelSpec
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Boxes [1, N, 4] and logits [1, N, C], by configured name or unambiguous shape."""
    classes = len(spec.labels)
    if spec.outputs is not None:
        missing = [n for n in (spec.outputs.boxes, spec.outputs.logits) if n not in outputs]
        if missing:
            raise ConfigurationError(
                f"Model {spec.key} has no outputs {missing}; it has {list(outputs)}.",
                details={"model": spec.key},
            )
        boxes, logits = outputs[spec.outputs.boxes], outputs[spec.outputs.logits]
    else:
        box_names = [n for n, o in outputs.items() if o.ndim == 3 and o.shape[-1] == 4]
        logit_names = [n for n, o in outputs.items() if o.ndim == 3 and o.shape[-1] == classes]
        if len(box_names) != 1 or len(logit_names) != 1 or box_names == logit_names:
            raise ConfigurationError(
                f"Cannot tell boxes from logits in the outputs of {spec.key} "
                f"({ {n: list(o.shape) for n, o in outputs.items()} }); set outputs.boxes and "
                "outputs.logits in the model spec.",
                details={"model": spec.key},
            )
        boxes, logits = outputs[box_names[0]], outputs[logit_names[0]]
    if (
        boxes.ndim != 3
        or boxes.shape[-1] != 4
        or logits.ndim != 3
        or logits.shape[-1] != classes
        or boxes.shape[1] != logits.shape[1]
    ):
        raise ConfigurationError(
            f"Model {spec.key} outputs boxes {list(boxes.shape)} / logits {list(logits.shape)} "
            f"are not DETR-style [1, N, 4] / [1, N, {classes}].",
            details={"model": spec.key},
        )
    return boxes, logits


type _Decoder = Callable[
    [dict[str, NDArray[np.float32]], ModelSpec, DetectParams, set[int] | None], _Detections
]
_DECODERS: dict[OutputFormat, _Decoder] = {
    OutputFormat.YOLO: _decode_yolo,
    OutputFormat.DETR: _decode_detr,
}


class FilterObjectsParams(OperationParams):
    labels: list[str] | None = Field(default=None, description="Keep only these labels.")
    min_confidence: float = Field(
        default=0, ge=0, le=1, description="Objects without a score always pass."
    )


@operation(
    "objects.filter",
    category="counting",
    params=FilterObjectsParams,
    inputs=(_OBJECTS,),
    outputs=(_OBJECTS,),
)
def filter_objects(
    inputs: Mapping[str, Any], params: FilterObjectsParams, _: ExecutionContext
) -> dict[str, Any]:
    """Keep objects by label and confidence, e.g. to count one class of a detector."""
    source: ObjectSet = inputs["objects"]
    wanted = set(params.labels) if params.labels else None
    kept = tuple(
        obj
        for obj in source.objects
        if (wanted is None or obj.label in wanted)
        and (obj.confidence is None or obj.confidence >= params.min_confidence)
    )
    label = ",".join(params.labels) if params.labels else source.label
    return {"objects": ObjectSet(kept, len(kept), source.method, label)}


OPERATIONS = (detect_onnx, filter_objects)
