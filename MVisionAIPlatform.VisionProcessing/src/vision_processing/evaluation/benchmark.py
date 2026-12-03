"""Run pipelines over a labelled dataset and report technical metrics.

Images go through ProcessingService, the same path as the HTTP API, so measured accuracy
and latency match what the C# backend will see (minus network and serialisation).

Each run also gets an acceptance verdict against criteria for going live (defaults from
the tray inspection design: at least 200 images, 99.5 % exactly right, at most 1 %
rejected by the quality gate, p95 latency at most 300 ms).

Usage::

    vision-benchmark --dataset data/trays --pipeline count-parts --pipeline binarize-otsu \
        --output reports/trays.json
    vision-benchmark --dataset data/trays --pipeline count-tray \
        --grid '{"threshold": {"min_contrast": [10, 20, 30]}}'
"""

import argparse
import contextlib
import itertools
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from vision_processing.contracts import ProcessRequest, ProcessResponse
from vision_processing.errors import EngineError, ImageQualityError
from vision_processing.evaluation.dataset import Dataset, LabelledImage
from vision_processing.evaluation.metrics import (
    Box,
    MatchResult,
    count_metrics,
    detection_metrics,
    latency_metrics,
    match_boxes,
    pocket_metrics,
)
from vision_processing.service import ProcessingService, build_service
from vision_processing.settings import Settings

NO_COUNT = "NO_COUNT"
"""Error code for images where the pipeline produced no count in the evaluated slot."""
POCKET_GRID_MISMATCH = "POCKET_GRID_MISMATCH"
"""Error code for images whose reported pockets do not match the labelled grid."""
REJECTED = ImageQualityError.code
MAX_GRID_RUNS = 256
POCKET = "pocket"
MISSING = "missing"
"""Placeholder state for a pocket of the grid that the pipeline did not report."""

type Overrides = dict[str, dict[str, Any]]


@dataclass(frozen=True, slots=True)
class AcceptanceCriteria:
    min_images: int = 200
    min_exact: float = 0.995
    """Share of images not rejected by the quality gate that must be exactly right."""
    max_reject: float = 0.01
    """Share of all images the quality gate may reject."""
    max_p95_ms: float = 300.0


class ImageOutcome(BaseModel):
    file: str
    true_count: int
    predicted_count: int | None = None
    error_code: str | None = None
    total_ms: float | None = None
    matches: dict[str, int] | None = None
    pockets_wrong: int | None = None

    @property
    def correct(self) -> bool:
        return (
            self.error_code is None
            and self.predicted_count == self.true_count
            and not self.pockets_wrong
        )


class PipelineReport(BaseModel):
    pipeline_id: str
    pipeline_version: int | None
    overrides: Overrides
    slot: str | None
    images: int
    failed: int
    count: dict[str, Any]
    detection: dict[str, Any] | None
    pockets: dict[str, Any] | None = None
    latency: dict[str, Any] | None
    acceptance: dict[str, Any]
    per_image: list[ImageOutcome]


class BenchmarkReport(BaseModel):
    dataset: str
    images: int
    iou_threshold: float
    pipelines: list[PipelineReport] = Field(default_factory=list)


def run_benchmark(
    service: ProcessingService,
    dataset: Dataset,
    pipeline_ids: list[str],
    *,
    overrides: Overrides | None = None,
    slot: str | None = None,
    iou_threshold: float = 0.5,
    criteria: AcceptanceCriteria | None = None,
) -> BenchmarkReport:
    report = BenchmarkReport(
        dataset=str(dataset.root), images=len(dataset.images), iou_threshold=iou_threshold
    )
    for pipeline_id in pipeline_ids:
        report.pipelines.append(
            _run_pipeline(
                service,
                dataset,
                pipeline_id,
                overrides or {},
                slot,
                iou_threshold,
                criteria or AcceptanceCriteria(),
            )
        )
    return report


def expand_grid(base: Overrides, grid: dict[str, Any]) -> list[Overrides]:
    """Every combination of the grid's values, each applied on top of ``base``.

    ``grid`` is ``{step_id: {param: [value, ...]}}``. Combinations are ordered as nested
    loops in the grid's order, the last parameter varying fastest.
    """
    axes: list[tuple[str, str, list[Any]]] = []
    for step, params in grid.items():
        if not isinstance(params, dict):
            raise ValueError(f"grid step '{step}' must map parameters to lists of values")
        for name, values in params.items():
            if not isinstance(values, list) or not values:
                raise ValueError(f"grid values for '{step}.{name}' must be a non-empty list")
            axes.append((step, name, values))
    runs = 1
    for _, _, values in axes:
        runs *= len(values)
    if runs > MAX_GRID_RUNS:
        raise ValueError(f"the grid has {runs} combinations; at most {MAX_GRID_RUNS} are run")
    combinations = []
    for chosen in itertools.product(*(values for _, _, values in axes)):
        overrides = {step: dict(params) for step, params in base.items()}
        for (step, name, _), value in zip(axes, chosen, strict=True):
            overrides.setdefault(step, {})[name] = value
        combinations.append(overrides)
    return combinations


def pocket_states(response: ProcessResponse, slot: str | None) -> list[list[str]] | None:
    """Pocket states reported in ``slot``, row by row; None when it reports no pockets."""
    found: dict[tuple[int, int], str] = {}
    for obj in response.objects:
        if obj.slot == slot and obj.kind == POCKET:
            found[(int(obj.attributes["row"]), int(obj.attributes["col"]))] = obj.label
    if not found:
        return None
    rows = 1 + max(row for row, _ in found)
    cols = 1 + max(col for _, col in found)
    return [[found.get((row, col), MISSING) for col in range(cols)] for row in range(rows)]


def _run_pipeline(
    service: ProcessingService,
    dataset: Dataset,
    pipeline_id: str,
    overrides: Overrides,
    slot: str | None,
    iou_threshold: float,
    criteria: AcceptanceCriteria,
) -> PipelineReport:
    request = ProcessRequest(pipeline_id=pipeline_id, overrides=overrides)
    outcomes: list[ImageOutcome] = []
    matches: list[MatchResult] = []
    pocket_truth: list[list[str]] = []
    pocket_reported: list[list[str]] = []
    version: int | None = None
    used_slot = slot

    # The first call pays one-off library initialisation (hundreds of ms); run it once
    # untimed so latency figures describe steady-state processing.
    # Errors are ignored here; the measured run reports them for this image.
    with contextlib.suppress(EngineError):
        service.process(
            dataset.read(dataset.images[0]),
            request,
            request_id="bench-warmup",
            correlation_id=f"bench-{pipeline_id}",
        )

    for index, image in enumerate(dataset.images):
        try:
            response = service.process(
                dataset.read(image),
                request,
                request_id=f"bench-{index}",
                correlation_id=f"bench-{pipeline_id}",
            )
        except EngineError as exc:
            outcomes.append(_failed(image, exc.code, matches))
            continue
        version = response.pipeline.version
        used_slot = used_slot or _default_slot(response)
        predicted = _count_for(response, used_slot)
        if predicted is None:
            outcomes.append(_failed(image, NO_COUNT, matches))
            continue
        outcome = ImageOutcome(
            file=image.file,
            true_count=image.true_count,
            predicted_count=predicted,
            total_ms=response.timing.total_ms,
        )
        if image.pockets is not None:
            reported = pocket_states(response, used_slot)
            if reported is None or _shape(reported) != _shape(image.pockets):
                outcomes.append(_failed(image, POCKET_GRID_MISMATCH, matches))
                continue
            truth = [state for row in image.pockets for state in row]
            flat = [state for row in reported for state in row]
            pocket_truth.append(truth)
            pocket_reported.append(flat)
            outcome.pockets_wrong = sum(t != r for t, r in zip(truth, flat, strict=True))
        if image.objects is not None:
            match = match_boxes(
                [obj.bbox for obj in image.objects],
                _boxes_for(response, used_slot),
                iou_threshold,
            )
            matches.append(match)
            outcome.matches = asdict(match)
        outcomes.append(outcome)

    succeeded = [o for o in outcomes if o.predicted_count is not None]
    counts = asdict(
        count_metrics(
            [o.true_count for o in succeeded], [o.predicted_count or 0 for o in succeeded]
        )
    )
    # Count metrics cover processed images only; coverage says how many that was.
    counts["coverage"] = round(len(succeeded) / len(outcomes), 4) if outcomes else 0.0
    latency = latency_metrics([o.total_ms for o in succeeded if o.total_ms is not None])
    return PipelineReport(
        pipeline_id=pipeline_id,
        pipeline_version=version,
        overrides=overrides,
        slot=used_slot,
        images=len(outcomes),
        failed=len(outcomes) - len(succeeded),
        count=counts,
        detection=asdict(detection_metrics(matches, iou_threshold)) if matches else None,
        pockets=asdict(pocket_metrics(pocket_truth, pocket_reported)) if pocket_truth else None,
        latency=asdict(latency) if latency else None,
        acceptance=_acceptance(outcomes, latency.p95_ms if latency else None, criteria),
        per_image=outcomes,
    )


def _shape(grid: list[list[str]]) -> tuple[int, ...]:
    return tuple(len(row) for row in grid)


def _acceptance(
    outcomes: list[ImageOutcome], p95_ms: float | None, criteria: AcceptanceCriteria
) -> dict[str, Any]:
    """Verdict against the criteria for going live.

    Images rejected by the quality gate are counted apart (the line takes them again);
    every other failure counts as a wrong result, as the backend gets no usable answer.
    """
    rejected = sum(o.error_code == REJECTED for o in outcomes)
    judged = len(outcomes) - rejected
    exact = sum(o.correct for o in outcomes) / judged if judged else 0.0
    reject_rate = rejected / len(outcomes) if outcomes else 0.0
    checks = {
        "images": len(outcomes) >= criteria.min_images,
        "exact": judged > 0 and exact >= criteria.min_exact,
        "reject": reject_rate <= criteria.max_reject,
        "latency": p95_ms is not None and p95_ms <= criteria.max_p95_ms,
    }
    return {
        "criteria": asdict(criteria),
        "images": len(outcomes),
        "rejected": rejected,
        "reject_rate": round(reject_rate, 4),
        "exact_rate": round(exact, 4),
        "p95_ms": p95_ms,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _failed(image: LabelledImage, code: str, matches: list[MatchResult]) -> ImageOutcome:
    """Record a failed image; its labelled boxes count as missed detections."""
    if image.objects is not None:
        matches.append(MatchResult(0, 0, len(image.objects)))
    return ImageOutcome(file=image.file, true_count=image.true_count, error_code=code)


def _default_slot(response: ProcessResponse) -> str | None:
    return response.counts[0].slot if response.counts else None


def _count_for(response: ProcessResponse, slot: str | None) -> int | None:
    return next((c.value for c in response.counts if c.slot == slot), None)


def _boxes_for(response: ProcessResponse, slot: str | None) -> list[Box]:
    return [
        (o.bbox.x, o.bbox.y, o.bbox.width, o.bbox.height)
        for o in response.objects
        if o.slot == slot
    ]


def _best(report: BenchmarkReport) -> PipelineReport:
    """Passing runs first, then most exact, fewest rejects, most processed, lowest error,
    fastest."""

    def rank(p: PipelineReport) -> tuple[Any, ...]:
        verdict = p.acceptance
        p95 = verdict["p95_ms"] if verdict["p95_ms"] is not None else float("inf")
        # Coverage before MAE: a run where every image failed has an MAE of 0 over no image.
        return (
            not verdict["passed"],
            -verdict["exact_rate"],
            verdict["reject_rate"],
            -p.count["coverage"],
            p.count["mae"],
            p95,
        )

    return min(report.pipelines, key=rank)


def _summary(report: BenchmarkReport) -> str:
    lines = [f"dataset: {report.dataset} ({report.images} images)"]
    header = (
        f"{'pipeline':<28}{'failed':>7}{'reject':>8}{'MAE':>8}{'bias':>8}{'accept':>8}"
        f"{'F1':>8}{'pockets':>9}{'p95 ms':>10}{'verdict':>9}  overrides"
    )
    lines += [header, "-" * len(header)]
    for p in report.pipelines:
        verdict = p.acceptance
        f1 = f"{p.detection['f1']:.3f}" if p.detection else "-"
        pockets = f"{p.pockets['accuracy']:.3f}" if p.pockets else "-"
        p95 = f"{p.latency['p95_ms']:.1f}" if p.latency else "-"
        passed = "PASS" if verdict["passed"] else "FAIL"
        lines.append(
            f"{p.pipeline_id:<28}{p.failed:>7}{verdict['reject_rate']:>8.3f}"
            f"{p.count['mae']:>8.3f}{p.count['bias']:>8.3f}{verdict['exact_rate']:>8.3f}"
            f"{f1:>8}{pockets:>9}{p95:>10}{passed:>9}  {json.dumps(p.overrides)}"
        )
    failed_checks = {
        name for p in report.pipelines for name, ok in p.acceptance["checks"].items() if not ok
    }
    if failed_checks:
        lines.append(f"failed checks: {', '.join(sorted(failed_checks))} (see 'acceptance')")
    if len(report.pipelines) > 1:
        best = _best(report)
        lines.append(f"best: {best.pipeline_id} {json.dumps(best.overrides)}")
    return "\n".join(lines)


def _unit_interval(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return value


def _fraction(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be in [0, 1]")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark pipelines on a labelled dataset.")
    parser.add_argument("--dataset", type=Path, required=True, help="Folder with labels.json.")
    parser.add_argument(
        "--pipeline", action="append", required=True, help="Catalog pipeline id (repeatable)."
    )
    parser.add_argument("--pipelines-dir", type=Path, help="Overrides VP_PIPELINES_DIR.")
    parser.add_argument("--overrides", default="{}", help="JSON: {step_id: {param: value}}.")
    parser.add_argument(
        "--grid",
        help="JSON: {step_id: {param: [values]}}; every combination is run on top of "
        f"--overrides (at most {MAX_GRID_RUNS}).",
    )
    parser.add_argument("--slot", help="Objects slot to evaluate (default: first count).")
    parser.add_argument("--iou", type=_unit_interval, default=0.5, help="IoU threshold (0-1].")
    defaults = AcceptanceCriteria()
    parser.add_argument("--min-images", type=int, default=defaults.min_images)
    parser.add_argument("--min-exact", type=_fraction, default=defaults.min_exact)
    parser.add_argument("--max-reject", type=_fraction, default=defaults.max_reject)
    parser.add_argument("--max-p95-ms", type=float, default=defaults.max_p95_ms)
    parser.add_argument("--output", type=Path, help="Write the full JSON report here.")
    parser.add_argument(
        "--strict", action="store_true", help="Exit with 1 unless a run passes acceptance."
    )
    args = parser.parse_args(argv)

    settings = Settings()
    if args.pipelines_dir is not None:
        settings = settings.model_copy(update={"pipelines_dir": args.pipelines_dir})
    criteria = AcceptanceCriteria(
        min_images=args.min_images,
        min_exact=args.min_exact,
        max_reject=args.max_reject,
        max_p95_ms=args.max_p95_ms,
    )
    try:
        service = build_service(settings)
        dataset = Dataset.load(args.dataset)
        base = _parse_overrides(json.loads(args.overrides))
        override_sets = [base]
        if args.grid is not None:
            grid = json.loads(args.grid)
            if not isinstance(grid, dict):
                raise ValueError("--grid must be a JSON object")
            override_sets = [_parse_overrides(o) for o in expand_grid(base, grid)]
        # Unknown ids and overrides that do not compile fail here, not on every image.
        for overrides in override_sets:
            for pipeline_id in args.pipeline:
                service.check_request(ProcessRequest(pipeline_id=pipeline_id, overrides=overrides))
        report: BenchmarkReport | None = None
        for overrides in override_sets:
            run = run_benchmark(
                service,
                dataset,
                args.pipeline,
                overrides=overrides,
                slot=args.slot,
                iou_threshold=args.iou,
                criteria=criteria,
            )
            if report is None:
                report = run
            else:
                report.pipelines.extend(run.pipelines)
        assert report is not None
    except (EngineError, ValueError) as exc:  # JSONDecodeError and ValidationError included
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(_summary(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"report: {args.output}")
    if args.strict and not any(p.acceptance["passed"] for p in report.pipelines):
        return 1
    return 0


def _parse_overrides(raw: Any) -> Overrides:
    """Validate overrides the way the API does."""
    return ProcessRequest.model_validate({"pipeline_id": "check", "overrides": raw}).overrides


if __name__ == "__main__":
    sys.exit(main())
