"""Turn a labelled dataset (labels.json with boxes) into COCO splits for training a detector.

The layout is the one RF-DETR reads: ``train/``, ``valid/`` and optionally ``test/``, each
holding its images and an ``_annotations.coco.json``. Category ids are 0..K-1 in name
order, so the detector's class index i is ``classes[i]``.

Images are written as PNG from the pixels the engine decodes (EXIF orientation applied),
so the boxes, labelled on the image as the engine sees it, fit the training images too.

Usage::

    vision-dataset-coco --dataset data/parts --output data/parts-coco --valid 0.2
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_processing.errors import ConfigurationError, EngineError
from vision_processing.evaluation.dataset import Dataset, LabelledImage

ANNOTATIONS_FILE = "_annotations.coco.json"


@dataclass
class CocoSummary:
    classes: list[str]
    splits: dict[str, int]
    skipped: list[str] = field(default_factory=list)
    """Images without boxes (count or pocket labels only), which cannot train a detector."""


def export_coco(
    dataset: Dataset, output: Path, *, valid: float, test: float, seed: int
) -> CocoSummary:
    if not 0 < valid < 1 or not 0 <= test < 1 or valid + test >= 1:
        raise ConfigurationError("valid must be in (0, 1), test in [0, 1), and together below 1.")
    if output.exists() and any(output.iterdir()):
        raise ConfigurationError(f"{output} is not empty; choose a new folder.")
    usable = [image for image in dataset.images if image.objects is not None]
    skipped = [image.file for image in dataset.images if image.objects is None]
    if not usable:
        raise ConfigurationError("No image in the dataset has boxes ('objects').")
    if len(usable) < 2:
        raise ConfigurationError("Training needs at least 2 images with boxes (train and valid).")
    names = {_png_name(image.file) for image in usable}
    if len(names) != len(usable):
        raise ConfigurationError("Two images differ only in their extension; rename one.")

    splits = _split(usable, valid, test, seed)
    classes = sorted({obj.label for image in usable for obj in image.objects or []})
    categories = [
        {"id": i, "name": name, "supercategory": "none"} for i, name in enumerate(classes)
    ]
    category_ids = {name: i for i, name in enumerate(classes)}
    for split, images in splits.items():
        if images:
            _write_split(dataset, output / split, images, categories, category_ids)
    return CocoSummary(
        classes=classes,
        splits={split: len(images) for split, images in splits.items() if images},
        skipped=skipped,
    )


def _split(
    images: list[LabelledImage], valid: float, test: float, seed: int
) -> dict[str, list[LabelledImage]]:
    """Seeded shuffle, then valid and test cut off the front; train keeps at least one."""
    order = np.random.default_rng(seed).permutation(len(images))
    shuffled = [images[i] for i in order]
    n_valid = max(1, round(len(images) * valid))
    n_test = round(len(images) * test) if test > 0 else 0
    if test > 0:
        n_test = max(1, n_test)
    if n_valid + n_test >= len(images):
        raise ConfigurationError(
            f"{len(images)} images with boxes leave none for training at these split sizes."
        )
    return {
        "train": shuffled[n_valid + n_test :],
        "valid": shuffled[:n_valid],
        "test": shuffled[n_valid : n_valid + n_test],
    }


def _write_split(
    dataset: Dataset,
    folder: Path,
    images: list[LabelledImage],
    categories: list[dict[str, Any]],
    category_ids: dict[str, int],
) -> None:
    folder.mkdir(parents=True)
    coco_images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, image in enumerate(images):
        pixels = cv2.imdecode(np.frombuffer(dataset.read(image), np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ConfigurationError(f"Image '{image.file}' cannot be decoded.")
        name = _png_name(image.file)
        if not cv2.imwrite(str(folder / name), pixels):
            raise ConfigurationError(f"Cannot write {folder / name}.")
        height, width = pixels.shape[:2]
        coco_images.append({"id": image_id, "file_name": name, "width": width, "height": height})
        for obj in image.objects or []:
            x, y, w, h = obj.bbox
            annotations.append(
                {
                    "id": len(annotations),
                    "image_id": image_id,
                    "category_id": category_ids[obj.label],
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
    content = {"images": coco_images, "annotations": annotations, "categories": categories}
    (folder / ANNOTATIONS_FILE).write_text(json.dumps(content), encoding="utf-8")


def _png_name(file: str) -> str:
    return Path(file).with_suffix(".png").name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export labels.json boxes as COCO splits.")
    parser.add_argument("--dataset", type=Path, required=True, help="Folder with labels.json.")
    parser.add_argument("--output", type=Path, required=True, help="New, empty folder.")
    parser.add_argument("--valid", type=float, default=0.2, help="Share for validation.")
    parser.add_argument("--test", type=float, default=0.0, help="Share held out for testing.")
    parser.add_argument("--seed", type=int, default=0, help="Fixes which images go where.")
    args = parser.parse_args(argv)
    try:
        summary = export_coco(
            Dataset.load(args.dataset),
            args.output,
            valid=args.valid,
            test=args.test,
            seed=args.seed,
        )
    except (EngineError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for name in summary.skipped:
        print(f"{name}: no boxes (not exported)", file=sys.stderr)
    sizes = ", ".join(f"{split} {count}" for split, count in summary.splits.items())
    print(f"{sizes}; classes: {', '.join(summary.classes)} -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
