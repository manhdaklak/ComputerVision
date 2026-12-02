import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from paths import SHIPPED_PIPELINES_DIR, TEST_PIPELINES_DIR
from synthetic import bgr_frame, discs_image, gray_frame

from vision_processing.errors import (
    ConfigurationError,
    InputValidationError,
    NotFoundError,
    ProcessingTimeoutError,
)
from vision_processing.operations import PortKind, default_registry
from vision_processing.pipeline import (
    PipelineCatalog,
    PipelineDefinition,
    apply_overrides,
    compile_pipeline,
    run_pipeline,
)

REGISTRY = default_registry()


def definition(*steps: dict[str, Any], pipeline_id: str = "test") -> PipelineDefinition:
    return PipelineDefinition.model_validate({"id": pipeline_id, "steps": list(steps)})


def compile_steps(*steps: dict[str, Any], pinned: bool = False):  # type: ignore[no-untyped-def]
    return compile_pipeline(definition(*steps), REGISTRY, require_pinned_versions=pinned)


def test_unpinned_operations_are_resolved_and_pinned() -> None:
    compiled = compile_steps({"op": "filter.blur"})

    assert compiled.steps[0].spec.key == "filter.blur@1"
    assert compiled.steps[0].id == "0"


def test_stored_pipelines_must_pin_versions() -> None:
    with pytest.raises(InputValidationError, match="pinned"):
        compile_steps({"op": "filter.blur"}, pinned=True)


@pytest.mark.parametrize(
    ("step", "message"),
    [
        ({"op": "does.not.exist"}, "Unknown operation"),
        ({"op": "filter.blur@9"}, "no version 9"),
        ({"op": "filter.blur", "params": {"kernel_size": 4}}, "Invalid parameters"),
        ({"op": "filter.blur", "inputs": {"image": "nowhere"}}, "no earlier step writes"),
        ({"op": "filter.blur", "inputs": {"picture": "image"}}, "no inputs named"),
        ({"op": "filter.blur", "outputs": {"img": "x"}}, "no outputs named"),
    ],
)
def test_invalid_steps_are_rejected_with_step_context(step: dict[str, Any], message: str) -> None:
    with pytest.raises(InputValidationError, match=message) as caught:
        compile_steps({"op": "color.convert", "params": {"to": "gray"}}, step)

    assert caught.value.details["step"] == "1"
    assert caught.value.details["step_index"] == 1


def test_duplicate_step_ids_are_rejected() -> None:
    with pytest.raises(InputValidationError, match="Duplicate"):
        compile_steps({"op": "filter.blur", "id": "a"}, {"op": "filter.blur", "id": "a"})


def test_slot_wiring_records_kinds() -> None:
    compiled = compile_steps({"op": "segment.threshold", "outputs": {"image": "mask"}})

    assert dict(compiled.slots) == {"image": PortKind.IMAGE, "mask": PortKind.IMAGE}
    assert dict(compiled.steps[0].inputs) == {"image": "image"}
    assert dict(compiled.steps[0].outputs) == {"image": "mask"}


def test_overrides_merge_by_step_id_or_index() -> None:
    base = definition(
        {"op": "segment.threshold", "id": "bin", "params": {"method": "fixed", "value": 10}},
        {"op": "filter.blur"},
    )

    merged = apply_overrides(base, {"bin": {"value": 200}, "1": {"kernel_size": 7}})

    assert merged.steps[0].params == {"method": "fixed", "value": 200}
    assert merged.steps[1].params == {"kernel_size": 7}
    assert base.steps[0].params["value"] == 10


def test_overrides_for_unknown_steps_are_rejected() -> None:
    with pytest.raises(InputValidationError) as caught:
        apply_overrides(definition({"op": "filter.blur"}), {"nope": {}})

    assert caught.value.details["unknown_steps"] == ["nope"]


def test_run_keeps_named_intermediate_slots() -> None:
    data = np.zeros((40, 60), dtype=np.uint8)
    data[10:20, 10:30] = 200
    compiled = compile_steps(
        {"op": "image.crop", "params": {"x": 5, "y": 5, "width": 40, "height": 30}},
        {
            "op": "segment.threshold",
            "params": {"method": "fixed", "value": 100},
            "outputs": {"image": "mask"},
        },
    )

    run = run_pipeline(compiled, gray_frame(data))

    assert run.slots["image"].data.shape == (30, 40)
    mask = run.slots["mask"]
    assert np.array_equal(np.argwhere(mask.data == 255).min(axis=0), [5, 5])
    assert mask.to_source_points([(5, 5)]).tolist() == [[10.0, 10.0]]
    assert [step.operation for step in run.steps] == ["image.crop@1", "segment.threshold@1"]


def test_expired_deadline_stops_before_the_next_step() -> None:
    compiled = compile_steps({"op": "filter.blur"}, {"op": "filter.blur"})

    with pytest.raises(ProcessingTimeoutError) as caught:
        run_pipeline(
            compiled, gray_frame(np.zeros((8, 8), dtype=np.uint8)), deadline=time.monotonic() - 1
        )

    assert caught.value.details["completed_steps"] == 0


def test_runtime_errors_carry_the_failing_step() -> None:
    compiled = compile_steps(
        {"op": "filter.blur"},
        {"op": "image.crop", "id": "roi", "params": {"x": 0, "y": 0, "width": 99, "height": 1}},
    )

    with pytest.raises(InputValidationError, match="outside") as caught:
        run_pipeline(compiled, gray_frame(np.zeros((8, 8), dtype=np.uint8)))

    assert caught.value.details["step"] == "roi"
    assert caught.value.details["operation"] == "image.crop@1"


def test_catalog_loads_test_pipelines() -> None:
    catalog = PipelineCatalog.load(TEST_PIPELINES_DIR, REGISTRY)

    entry = catalog.get("crop-threshold")
    assert entry.definition.version == 3
    assert [step.spec.key for step in entry.compiled.steps] == [
        "image.crop@1",
        "segment.threshold@1",
    ]
    with pytest.raises(NotFoundError):
        catalog.get("missing")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("id: x\nsteps:\n  - op: filter.blur\n", "pinned"),
        ("id: x\nsteps: [\n", "Cannot read"),
        ("id: x\nsteps: []\n", "schema"),
        ("id: x\nunknown: 1\nsteps:\n  - op: filter.blur@1\n", "schema"),
        # Empty YAML values are nulls; stored pipelines stay strict about them.
        ("id: x\nversion:\nsteps:\n  - op: filter.blur@1\n", "schema"),
        ("id: x\nsteps:\n  - op: filter.blur@1\n    params:\n", "schema"),
    ],
)
def test_invalid_pipeline_files_fail_startup(tmp_path: Path, content: str, message: str) -> None:
    (tmp_path / "bad.yaml").write_text(content, encoding="utf-8")

    with pytest.raises(ConfigurationError, match=message):
        PipelineCatalog.load(tmp_path, REGISTRY)


def test_duplicate_pipeline_ids_fail_startup(tmp_path: Path) -> None:
    for name in ("a.yaml", "b.yaml"):
        (tmp_path / name).write_text("id: same\nsteps:\n  - op: filter.blur@1\n", "utf-8")

    with pytest.raises(ConfigurationError, match="defined twice"):
        PipelineCatalog.load(tmp_path, REGISTRY)


def test_missing_pipelines_directory_fails_startup(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="does not exist"):
        PipelineCatalog.load(tmp_path / "absent", REGISTRY)


def test_shipped_binarize_pipeline_recovers_parts() -> None:
    catalog = PipelineCatalog.load(SHIPPED_PIPELINES_DIR, REGISTRY)
    centres = [(40, 40), (120, 40), (200, 40), (80, 110), (160, 110)]
    image, truth = discs_image(240, 150, centres, radius=18)
    noise = np.random.default_rng(5).normal(0, 8, image.shape)
    noisy = np.clip(image + noise, 0, 255).astype(np.uint8)

    run = run_pipeline(catalog.get("binarize-otsu").compiled, bgr_frame(np.dstack([noisy] * 3)))

    mask = run.slots["mask"].data > 0
    overlap = np.logical_and(mask, truth > 0).sum() / np.logical_or(mask, truth > 0).sum()
    assert overlap > 0.95
