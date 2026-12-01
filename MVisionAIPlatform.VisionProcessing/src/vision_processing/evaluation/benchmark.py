"""Run pipelines over a labelled dataset and report technical metrics.

Images go through ProcessingService, the same path as the HTTP API, so measured accuracy
and latency match what the C# backend will see (minus network and serialisation).

Usage::

    vision-benchmark --dataset data/trays --pipeline count-parts --pipeline binarize-otsu \
        --output reports/trays.json
"""

import argparse
import contextlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from vision_processing.contracts import ProcessRequest, ProcessResponse
from vision_processing.errors import EngineError
from vision_processing.evaluation.dataset import Dataset, LabelledImage
from vision_processing.evaluation.metrics import (
    Box,
    MatchResult,
    count_metrics,
    detection_metrics,
    latency_metrics,
    match_boxes,
)
from vision_processing.service import ProcessingService, build_service
from vision_processing.settings import Settings

NO_COUNT = "NO_COUNT"
"""Error code for images where the pipeline produced no count in the evaluated slot."""


class ImageOutcome(BaseModel):
    file: str
    true_count: int
    predicted_count: int | None = None
    error_code: str | None = None
    total_ms: float | None = None
    matches: dict[str, int] | None = None


class PipelineReport(BaseModel):
    pipeline_id: str
    pipeline_version: int | None
    overrides: dict[str, dict[str, Any]]
    slot: str | None
    images: int
    failed: int
    count: dict[str, Any]
    detection: dict[str, Any] | None
    latency: dict[str, Any] | None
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
    overrides: dict[str, dict[str, Any]] | None = None,
    slot: str | None = None,
    iou_threshold: float = 0.5,
) -> BenchmarkReport:
    report = BenchmarkReport(
        dataset=str(dataset.root), images=len(dataset.images), iou_threshold=iou_threshold
    )
    for pipeline_id in pipeline_ids:
        report.pipelines.append(
            _run_pipeline(service, dataset, pipeline_id, overrides or {}, slot, iou_threshold)
        )
    return report


def _run_pipeline(
    service: ProcessingService,
    dataset: Dataset,
    pipeline_id: str,
    overrides: dict[str, dict[str, Any]],
    slot: str | None,
    iou_threshold: float,
) -> PipelineReport:
    request = ProcessRequest(pipeline_id=pipeline_id, overrides=overrides)
    outcomes: list[ImageOutcome] = []
    matches: list[MatchResult] = []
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
        latency=asdict(latency) if latency else None,
        per_image=outcomes,
    )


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


def _summary(report: BenchmarkReport) -> str:
    lines = [f"dataset: {report.dataset} ({report.images} images)"]
    header = (
        f"{'pipeline':<28}{'failed':>7}{'MAE':>8}{'bias':>8}{'exact':>8}{'F1':>8}{'p95 ms':>10}"
    )
    lines += [header, "-" * len(header)]
    for p in report.pipelines:
        f1 = f"{p.detection['f1']:.3f}" if p.detection else "-"
        p95 = f"{p.latency['p95_ms']:.1f}" if p.latency else "-"
        lines.append(
            f"{p.pipeline_id:<28}{p.failed:>7}{p.count['mae']:>8.3f}{p.count['bias']:>8.3f}"
            f"{p.count['exact_accuracy']:>8.3f}{f1:>8}{p95:>10}"
        )
    return "\n".join(lines)


def _unit_interval(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark pipelines on a labelled dataset.")
    parser.add_argument("--dataset", type=Path, required=True, help="Folder with labels.json.")
    parser.add_argument(
        "--pipeline", action="append", required=True, help="Catalog pipeline id (repeatable)."
    )
    parser.add_argument("--pipelines-dir", type=Path, help="Overrides VP_PIPELINES_DIR.")
    parser.add_argument("--overrides", default="{}", help="JSON: {step_id: {param: value}}.")
    parser.add_argument("--slot", help="Objects slot to evaluate (default: first count).")
    parser.add_argument("--iou", type=_unit_interval, default=0.5, help="IoU threshold (0-1].")
    parser.add_argument("--output", type=Path, help="Write the full JSON report here.")
    args = parser.parse_args(argv)

    settings = Settings()
    if args.pipelines_dir is not None:
        settings = settings.model_copy(update={"pipelines_dir": args.pipelines_dir})
    try:
        service = build_service(settings)
        dataset = Dataset.load(args.dataset)
        overrides = ProcessRequest.model_validate(
            {"pipeline_id": "check", "overrides": json.loads(args.overrides)}
        ).overrides
        for pipeline_id in args.pipeline:
            service.catalog.get(pipeline_id)  # unknown ids fail here, not on every image
        report = run_benchmark(
            service,
            dataset,
            args.pipeline,
            overrides=overrides,
            slot=args.slot,
            iou_threshold=args.iou,
        )
    except (EngineError, json.JSONDecodeError, ValidationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(_summary(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
