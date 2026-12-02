"""Operation specification: the single abstraction for every processing step.

An operation is a plain function plus metadata. It reads named, typed inputs and returns
named, typed outputs, so the pipeline can validate wiring before running anything.
Capability (``category``) is metadata only; there is no separate capability layer.
"""

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import cv2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vision_processing.errors import EngineError, InputValidationError, OperationError
from vision_processing.imaging.decode import ImageLimits
from vision_processing.imaging.frame import ImageFrame
from vision_processing.objects import ObjectSet
from vision_processing.runtime.references import ReferenceStore
from vision_processing.runtime.store import ModelStore


class OperationParams(BaseModel):
    """Base for operation parameters: unknown keys and NaN/inf are rejected, values immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class PortKind(StrEnum):
    """Kind of value flowing between steps. New kinds arrive with the operations using them."""

    IMAGE = "image"
    OBJECTS = "objects"

    @property
    def python_type(self) -> type:
        return {PortKind.IMAGE: ImageFrame, PortKind.OBJECTS: ObjectSet}[self]


@dataclass(frozen=True, slots=True)
class Port:
    name: str
    kind: PortKind


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """Shared resources an operation may need beyond its inputs and params."""

    models: ModelStore | None = None
    references: ReferenceStore | None = None
    # Operations that allocate new images keep them within the configured input limit,
    # so parameters cannot be used to allocate arbitrary memory.
    max_output_pixels: int = ImageLimits().max_pixels


class ModelParams(OperationParams):
    """Base for operations that run a model; the pipeline compiler checks ``model_id``."""

    model_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


type OperationFunction = Callable[[Mapping[str, Any], Any, ExecutionContext], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class OperationSpec:
    name: str
    version: int
    category: str
    description: str
    params_model: type[OperationParams]
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    function: OperationFunction

    @property
    def key(self) -> str:
        return f"{self.name}@{self.version}"

    def parse_params(self, raw: Mapping[str, Any] | None) -> OperationParams:
        try:
            return self.params_model.model_validate(dict(raw or {}))
        except ValidationError as exc:
            # The rejected values are left out so request data is not echoed back.
            errors = [
                {"loc": list(err["loc"]), "msg": err["msg"], "type": err["type"]}
                for err in exc.errors()
            ]
            raise InputValidationError(
                f"Invalid parameters for operation {self.key}.",
                details={"operation": self.key, "errors": errors},
            ) from exc

    def execute(
        self,
        inputs: Mapping[str, Any],
        params: OperationParams | Mapping[str, Any] | None = None,
        context: ExecutionContext | None = None,
    ) -> dict[str, Any]:
        if not isinstance(params, OperationParams):
            params = self.parse_params(params)
        elif not isinstance(params, self.params_model):
            raise TypeError(f"{self.key} expects {self.params_model.__name__}.")
        self._check_inputs(inputs)
        try:
            outputs = self.function(inputs, params, context or ExecutionContext())
        except EngineError:
            raise
        except cv2.error as exc:
            raise OperationError(
                f"Operation {self.key} failed in OpenCV.", details={"operation": self.key}
            ) from exc
        self._check_outputs(outputs)
        return outputs

    def _check_inputs(self, inputs: Mapping[str, Any]) -> None:
        missing = [port.name for port in self.inputs if port.name not in inputs]
        if missing:
            raise InputValidationError(
                f"Operation {self.key} is missing inputs.",
                details={"operation": self.key, "missing": missing},
            )
        for port in self.inputs:
            if not isinstance(inputs[port.name], port.kind.python_type):
                raise InputValidationError(
                    f"Operation {self.key} expects input '{port.name}' to be {port.kind}.",
                    details={"operation": self.key, "port": port.name},
                )

    def _check_outputs(self, outputs: Mapping[str, Any]) -> None:
        # A mismatch here is a bug in the operation, not a caller error.
        declared = {port.name: port.kind for port in self.outputs}
        if set(outputs) != set(declared) or any(
            not isinstance(outputs[name], kind.python_type) for name, kind in declared.items()
        ):
            raise OperationError(
                f"Operation {self.key} returned outputs that do not match its declaration.",
                details={"operation": self.key},
            )


_IMAGE_PORT = Port("image", PortKind.IMAGE)


def image_operation[P: OperationParams](
    name: str,
    *,
    category: str,
    params: type[P],
    version: int = 1,
) -> Callable[[Callable[[ImageFrame, P], ImageFrame]], OperationSpec]:
    """Turn ``fn(frame, params) -> frame`` into an OperationSpec reading and writing ``image``."""

    def decorate(fn: Callable[[ImageFrame, P], ImageFrame]) -> OperationSpec:
        @functools.wraps(fn)
        def run(inputs: Mapping[str, Any], parsed: P, _: ExecutionContext) -> dict[str, Any]:
            return {"image": fn(inputs["image"], parsed)}

        return OperationSpec(
            name=name,
            version=version,
            category=category,
            description=(fn.__doc__ or "").strip(),
            params_model=params,
            inputs=(_IMAGE_PORT,),
            outputs=(_IMAGE_PORT,),
            function=run,
        )

    return decorate


_MASK_PORT = Port("mask", PortKind.IMAGE)
_OBJECTS_PORT = Port("objects", PortKind.OBJECTS)


def mask_to_objects_operation[P: OperationParams](
    name: str,
    *,
    category: str,
    params: type[P],
    version: int = 1,
) -> Callable[[Callable[[ImageFrame, P], ObjectSet]], OperationSpec]:
    """Turn ``fn(mask, params) -> ObjectSet`` into a spec reading ``mask``, writing ``objects``.

    The input port is named ``mask`` so it reads the slot a thresholding step usually
    writes to, without explicit wiring.
    """

    def decorate(fn: Callable[[ImageFrame, P], ObjectSet]) -> OperationSpec:
        key = f"{name}@{version}"

        @functools.wraps(fn)
        def run(inputs: Mapping[str, Any], parsed: P, _: ExecutionContext) -> dict[str, Any]:
            mask: ImageFrame = inputs["mask"]
            if mask.channels != 1:
                raise InputValidationError(
                    f"Operation {key} expects a single-channel mask; threshold the image first.",
                    details={"operation": key, "color": str(mask.color)},
                )
            return {"objects": fn(mask, parsed)}

        return OperationSpec(
            name=name,
            version=version,
            category=category,
            description=(fn.__doc__ or "").strip(),
            params_model=params,
            inputs=(_MASK_PORT,),
            outputs=(_OBJECTS_PORT,),
            function=run,
        )

    return decorate


def operation[P: OperationParams](
    name: str,
    *,
    category: str,
    params: type[P],
    inputs: tuple[Port, ...],
    outputs: tuple[Port, ...],
    version: int = 1,
) -> Callable[[Callable[[Mapping[str, Any], P, ExecutionContext], dict[str, Any]]], OperationSpec]:
    """General form for operations with several ports or needing the execution context."""

    def decorate(
        fn: Callable[[Mapping[str, Any], P, ExecutionContext], dict[str, Any]],
    ) -> OperationSpec:
        return OperationSpec(
            name=name,
            version=version,
            category=category,
            description=(fn.__doc__ or "").strip(),
            params_model=params,
            inputs=inputs,
            outputs=outputs,
            function=fn,
        )

    return decorate
