"""Write a draft labels file from what a pipeline finds, for people to check and correct.

Correcting a count or a pocket state is much faster than labelling from scratch. The
draft is only as good as the pipeline: every entry must be checked against the image
before the file is renamed to ``labels.json``, or the benchmark would measure the
pipeline against itself.

Usage::

    vision-prelabel --images data/trays --pipeline count-pockets
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from vision_processing.contracts import ProcessRequest
from vision_processing.errors import EngineError
from vision_processing.evaluation.benchmark import MISSING, pocket_states
from vision_processing.evaluation.dataset import LabelsFile
from vision_processing.service import ProcessingService, build_service
from vision_processing.settings import Settings

DRAFT_FILE = "labels.draft.json"
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})


def draft_labels(
    service: ProcessingService,
    images: list[Path],
    request: ProcessRequest,
    slot: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Labels for the images the pipeline processed, and error codes for the others."""
    entries: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    used_slot = slot
    for index, path in enumerate(images):
        try:
            response = service.process(
                path.read_bytes(),
                request,
                request_id=f"prelabel-{index}",
                correlation_id="prelabel",
            )
        except EngineError as exc:
            failures[path.name] = exc.code
            continue
        # Fixed by the first processed image, as the benchmark does.
        used_slot = used_slot or (response.counts[0].slot if response.counts else None)
        pockets = pocket_states(response, used_slot)
        count = next((c.value for c in response.counts if c.slot == used_slot), None)
        if pockets is not None and any(MISSING in row for row in pockets):
            failures[path.name] = "POCKET_GRID_INCOMPLETE"
        elif pockets is not None:
            entries.append({"file": path.name, "pockets": pockets})
        elif count is not None:
            entries.append({"file": path.name, "count": count})
        else:
            failures[path.name] = "NO_COUNT"
    return entries, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Draft labels.json from a pipeline's results, for review."
    )
    parser.add_argument("--images", type=Path, required=True, help="Folder of images.")
    parser.add_argument("--pipeline", required=True, help="Catalog pipeline id.")
    parser.add_argument("--pipelines-dir", type=Path, help="Overrides VP_PIPELINES_DIR.")
    parser.add_argument("--overrides", default="{}", help="JSON: {step_id: {param: value}}.")
    parser.add_argument("--slot", help="Objects slot to label (default: first count).")
    parser.add_argument("--output", type=Path, help=f"Default: <images>/{DRAFT_FILE}.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing file.")
    args = parser.parse_args(argv)

    output: Path = args.output or args.images / DRAFT_FILE
    if output.exists() and not args.force:
        print(f"error: {output} exists; pass --force to overwrite it.", file=sys.stderr)
        return 2
    settings = Settings()
    if args.pipelines_dir is not None:
        settings = settings.model_copy(update={"pipelines_dir": args.pipelines_dir})
    try:
        images = sorted(
            p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            raise ValueError(f"no images in {args.images}")
        service = build_service(settings)
        request = ProcessRequest.model_validate(
            {"pipeline_id": args.pipeline, "overrides": json.loads(args.overrides)}
        )
        service.check_request(request)  # a bad id or override fails once, not per image
        entries, failures = draft_labels(service, images, request, args.slot)
    except (EngineError, OSError, ValueError) as exc:  # JSON and validation errors included
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for name, code in failures.items():
        print(f"{name}: {code} (not in the draft)", file=sys.stderr)
    if not entries:
        print("error: no image could be labelled.", file=sys.stderr)
        return 1
    try:
        LabelsFile.model_validate({"images": entries})  # the draft must load as a dataset
    except ValidationError as exc:
        print(f"error: the draft does not match the dataset schema: {exc}", file=sys.stderr)
        return 1
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"images": entries}, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot write {output}: {exc}", file=sys.stderr)
        return 2
    print(f"{len(entries)} images labelled, {len(failures)} skipped: {output}")
    print("Check every entry against its image before renaming the file to labels.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
