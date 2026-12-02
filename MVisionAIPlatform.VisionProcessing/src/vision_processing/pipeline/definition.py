"""Pipeline definitions and their compilation into validated, version-pinned steps.

A pipeline is a linear list of steps sharing named slots. Each step reads its input ports
from slots and writes its output ports to slots; by default a port uses the slot of the
same name, so a plain image chain needs no wiring at all.
"""

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from pydantic import ConfigDict, Field

from vision_processing.errors import InputValidationError
from vision_processing.null_input import NullMeansDefault
from vision_processing.operations.base import (
    ModelParams,
    OperationParams,
    OperationSpec,
    PortKind,
)
from vision_processing.operations.registry import OperationRegistry

INPUT_SLOT = "image"
_NAME = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"
_OP_REF = re.compile(rf"(?P<name>{_NAME})(?:@(?P<version>[1-9][0-9]*))?")


class StepDefinition(NullMeansDefault):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: str = Field(
        pattern=rf"^{_NAME}(@[1-9][0-9]*)?$",
        description="Operation name, optionally pinned: 'image.crop' or 'image.crop@1'.",
    )
    id: str | None = Field(
        default=None, pattern=rf"^{_NAME}$", description="Defaults to the step index."
    )
    params: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, str] = Field(default_factory=dict, description="Port name to slot name.")
    outputs: dict[str, str] = Field(default_factory=dict, description="Port name to slot name.")


class PipelineDefinition(NullMeansDefault):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=rf"^{_NAME}$")
    version: int = Field(default=1, ge=1)
    description: str = ""
    steps: list[StepDefinition] = Field(min_length=1, max_length=100)


@dataclass(frozen=True, slots=True)
class CompiledStep:
    id: str
    index: int
    spec: OperationSpec
    params: OperationParams
    inputs: Mapping[str, str]
    outputs: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class CompiledPipeline:
    id: str
    version: int
    steps: tuple[CompiledStep, ...]
    slots: Mapping[str, PortKind]
    """Every slot available after the last step, with its kind."""


def apply_overrides(
    definition: PipelineDefinition, overrides: Mapping[str, Mapping[str, Any]]
) -> PipelineDefinition:
    """Merge per-step parameter overrides, keyed by step id (or index when no id is set)."""
    step_ids = [step.id or str(index) for index, step in enumerate(definition.steps)]
    unknown = sorted(set(overrides) - set(step_ids))
    if unknown:
        raise InputValidationError(
            "Overrides refer to unknown steps.", details={"unknown_steps": unknown}
        )
    steps = [
        step.model_copy(update={"params": {**step.params, **overrides[step_id]}})
        if step_id in overrides
        else step
        for step, step_id in zip(definition.steps, step_ids, strict=True)
    ]
    return definition.model_copy(update={"steps": steps})


def compile_pipeline(
    definition: PipelineDefinition,
    registry: OperationRegistry,
    *,
    require_pinned_versions: bool = False,
    model_ids: Collection[str] | None = None,
) -> CompiledPipeline:
    """Resolve operations, validate params and slot wiring, and pin operation versions.

    When ``model_ids`` is given, steps that run a model must name one of them, so a typo
    in a model id fails here rather than on the first image.
    """
    slots: dict[str, PortKind] = {INPUT_SLOT: PortKind.IMAGE}
    seen_ids: set[str] = set()
    compiled: list[CompiledStep] = []

    for index, step in enumerate(definition.steps):
        step_id = step.id or str(index)
        context = {"step": step_id, "step_index": index}
        if step_id in seen_ids:
            raise InputValidationError(f"Duplicate step id '{step_id}'.", details=context)
        seen_ids.add(step_id)

        spec = _resolve(step.op, registry, require_pinned_versions, context)
        try:
            params = spec.parse_params(step.params)
        except InputValidationError as exc:
            exc.details.update(context)
            raise
        if (
            model_ids is not None
            and isinstance(params, ModelParams)
            and params.model_id not in model_ids
        ):
            raise InputValidationError(
                f"Step '{step_id}' uses unknown model '{params.model_id}'.",
                details={**context, "model_id": params.model_id, "available": sorted(model_ids)},
            )

        inputs = _wire(step.inputs, spec, "inputs", context)
        for port in spec.inputs:
            slot = inputs[port.name]
            if slot not in slots:
                raise InputValidationError(
                    f"Step '{step_id}' reads slot '{slot}', which no earlier step writes.",
                    details={**context, "slot": slot},
                )
            if slots[slot] is not port.kind:
                raise InputValidationError(
                    f"Step '{step_id}' expects slot '{slot}' to hold {port.kind}, "
                    f"but it holds {slots[slot]}.",
                    details={**context, "slot": slot},
                )
        outputs = _wire(step.outputs, spec, "outputs", context)
        for port in spec.outputs:
            slots[outputs[port.name]] = port.kind

        compiled.append(
            CompiledStep(
                id=step_id,
                index=index,
                spec=spec,
                params=params,
                inputs=MappingProxyType(inputs),
                outputs=MappingProxyType(outputs),
            )
        )

    return CompiledPipeline(
        id=definition.id,
        version=definition.version,
        steps=tuple(compiled),
        slots=MappingProxyType(slots),
    )


def _resolve(
    reference: str, registry: OperationRegistry, require_pinned: bool, context: dict[str, Any]
) -> OperationSpec:
    match = _OP_REF.fullmatch(reference)
    assert match is not None  # guaranteed by the StepDefinition pattern
    version = match["version"]
    if version is None and require_pinned:
        raise InputValidationError(
            f"Operation '{reference}' must be pinned to a version, e.g. '{reference}@1'.",
            details=context,
        )
    try:
        return registry.get(match["name"], int(version) if version else None)
    except InputValidationError as exc:
        exc.details.update(context)
        raise


def _wire(
    mapping: Mapping[str, str], spec: OperationSpec, direction: str, context: dict[str, Any]
) -> dict[str, str]:
    ports = spec.inputs if direction == "inputs" else spec.outputs
    unknown = sorted(set(mapping) - {port.name for port in ports})
    if unknown:
        raise InputValidationError(
            f"Operation {spec.key} has no {direction} named {unknown}.",
            details={**context, "unknown_ports": unknown},
        )
    return {port.name: mapping.get(port.name, port.name) for port in ports}
