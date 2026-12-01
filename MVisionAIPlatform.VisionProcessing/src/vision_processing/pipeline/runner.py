"""Executes a compiled pipeline on one image."""

import logging
import time
from dataclasses import dataclass
from typing import Any

from vision_processing.errors import EngineError, ProcessingTimeoutError
from vision_processing.imaging.frame import ImageFrame
from vision_processing.operations.base import ExecutionContext
from vision_processing.pipeline.definition import INPUT_SLOT, CompiledPipeline

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StepRun:
    id: str
    index: int
    operation: str
    duration_ms: float


@dataclass(frozen=True, slots=True)
class PipelineRun:
    slots: dict[str, Any]
    steps: tuple[StepRun, ...]
    duration_ms: float


def run_pipeline(
    pipeline: CompiledPipeline,
    image: ImageFrame,
    *,
    deadline: float | None = None,
    context: ExecutionContext | None = None,
) -> PipelineRun:
    """Run every step in order. ``deadline`` is a ``time.monotonic()`` value.

    The deadline is checked between steps: a step that is already running cannot be
    interrupted, so one slow step can overrun it.
    """
    slots: dict[str, Any] = {INPUT_SLOT: image}
    runs: list[StepRun] = []
    started = time.perf_counter()

    for step in pipeline.steps:
        step_context = {"step": step.id, "step_index": step.index, "operation": step.spec.key}
        if deadline is not None and time.monotonic() > deadline:
            raise ProcessingTimeoutError(
                "Processing exceeded its time budget.",
                details={**step_context, "completed_steps": len(runs)},
            )
        step_started = time.perf_counter()
        try:
            outputs = step.spec.execute(
                {port: slots[slot] for port, slot in step.inputs.items()},
                step.params,
                context,
            )
        except EngineError as exc:
            exc.details.update(step_context)
            raise
        for port, value in outputs.items():
            slots[step.outputs[port]] = value

        duration_ms = round((time.perf_counter() - step_started) * 1000, 3)
        runs.append(StepRun(step.id, step.index, step.spec.key, duration_ms))
        logger.debug("step completed", extra={**step_context, "duration_ms": duration_ms})

    total_ms = round((time.perf_counter() - started) * 1000, 3)
    return PipelineRun(slots=slots, steps=tuple(runs), duration_ms=total_ms)
