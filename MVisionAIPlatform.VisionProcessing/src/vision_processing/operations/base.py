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
from pydantic import BaseModel, ConfigDict, ValidationError

from vision_processing.errors import EngineError, InputValidationError, OperationError
from vision_processing.imaging.frame import ImageFrame


class OperationParams(BaseModel):
    """Base for operation parameters: unknown keys and NaN/inf are rejected, values immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class PortKind(StrEnum):
    """Kind of value flowing between steps. New kinds arrive with the operations using them."""

    IMAGE = "image"

    @property
    def python_type(self) -> type:
        return {PortKind.IMAGE: ImageFrame}[self]


@dataclass(frozen=True, slots=True)
class Port:
    name: str
    kind: PortKind


type OperationFunction = Callable[[Mapping[str, Any], Any], dict[str, Any]]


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
        self, inputs: Mapping[str, Any], params: OperationParams | Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        if not isinstance(params, OperationParams):
            params = self.parse_params(params)
        elif not isinstance(params, self.params_model):
            raise TypeError(f"{self.key} expects {self.params_model.__name__}.")
        self._check_inputs(inputs)
        try:
            outputs = self.function(inputs, params)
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
        def run(inputs: Mapping[str, Any], parsed: P) -> dict[str, Any]:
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
