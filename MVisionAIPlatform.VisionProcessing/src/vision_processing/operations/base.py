"""Operation specification: the single abstraction for every processing step.

An operation is a plain function plus metadata. It reads named inputs and returns named
outputs, so the pipeline (M2) can wire steps together without knowing what they do.
Capability (``category``) is metadata only; there is no separate capability layer.
"""

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import cv2
from pydantic import BaseModel, ConfigDict, ValidationError

from vision_processing.errors import EngineError, InputValidationError, OperationError
from vision_processing.imaging.frame import ImageFrame


class OperationParams(BaseModel):
    """Base for operation parameters: unknown keys and NaN/inf are rejected, values immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


type OperationFunction = Callable[[Mapping[str, Any], Any], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class OperationSpec:
    name: str
    version: int
    category: str
    description: str
    params_model: type[OperationParams]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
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
        missing = [name for name in self.inputs if name not in inputs]
        if missing:
            raise InputValidationError(
                f"Operation {self.key} is missing inputs.",
                details={"operation": self.key, "missing": missing},
            )
        try:
            return self.function(inputs, params)
        except EngineError:
            raise
        except cv2.error as exc:
            raise OperationError(
                f"Operation {self.key} failed in OpenCV.", details={"operation": self.key}
            ) from exc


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
            frame = inputs["image"]
            if not isinstance(frame, ImageFrame):
                raise InputValidationError(
                    f"Operation {name}@{version} expects an image input.",
                    details={"operation": f"{name}@{version}"},
                )
            return {"image": fn(frame, parsed)}

        return OperationSpec(
            name=name,
            version=version,
            category=category,
            description=(fn.__doc__ or "").strip(),
            params_model=params,
            inputs=("image",),
            outputs=("image",),
            function=run,
        )

    return decorate
