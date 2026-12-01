"""Labelled image sets for benchmarking.

A dataset is a folder with images and a ``labels.json``::

    {"images": [
        {"file": "tray_001.png", "count": 12},
        {"file": "tray_002.png", "objects": [{"label": "part", "bbox": [x, y, w, h]}]}
    ]}

``count`` defaults to the number of ``objects``; boxes are optional and enable precision /
recall. Coordinates are pixels of the image as stored (after EXIF orientation).
"""

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vision_processing.errors import ConfigurationError

LABELS_FILE = "labels.json"


class LabelledObject(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = "object"
    bbox: tuple[float, float, float, float] = Field(description="x, y, width, height")


class LabelledImage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str
    count: int | None = Field(default=None, ge=0)
    objects: list[LabelledObject] | None = None

    @model_validator(mode="after")
    def _has_truth(self) -> Self:
        if self.count is None and self.objects is None:
            raise ValueError("give 'count', 'objects' or both")
        if self.count is not None and self.objects is not None and self.count != len(self.objects):
            raise ValueError("'count' differs from the number of 'objects'")
        return self

    @property
    def true_count(self) -> int:
        return self.count if self.count is not None else len(self.objects or [])


class LabelsFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    images: list[LabelledImage] = Field(min_length=1)


class Dataset:
    def __init__(self, root: Path, images: list[LabelledImage]) -> None:
        self.root = root
        self.images = images

    @classmethod
    def load(cls, root: Path) -> "Dataset":
        labels_path = root / LABELS_FILE
        try:
            labels = LabelsFile.model_validate_json(labels_path.read_bytes())
        except OSError as exc:
            raise ConfigurationError(f"Cannot read {labels_path}: {exc}") from exc
        except ValidationError as exc:
            raise ConfigurationError(
                f"{labels_path} does not match the dataset schema.",
                details={"errors": exc.errors(include_input=False)},
            ) from exc

        resolved_root = root.resolve()
        for image in labels.images:
            path = (root / image.file).resolve()
            # Keep a hostile labels file from reading files outside the dataset folder.
            if not path.is_relative_to(resolved_root):
                raise ConfigurationError(f"Image '{image.file}' lies outside the dataset folder.")
            if not path.is_file():
                raise ConfigurationError(f"Image '{image.file}' listed in labels.json is missing.")
        return cls(root, list(labels.images))

    def read(self, image: LabelledImage) -> bytes:
        return (self.root / image.file).read_bytes()
