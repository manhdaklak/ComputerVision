"""Labelled image sets for benchmarking.

A dataset is a folder with images and a ``labels.json``::

    {"images": [
        {"file": "tray_001.png", "count": 12},
        {"file": "tray_002.png", "objects": [{"label": "part", "bbox": [x, y, w, h]}]},
        {"file": "tray_003.png", "pockets": [["filled", "empty"], ["overfilled", "filled"]]}
    ]}

``count`` defaults to the number of ``objects``; boxes are optional and enable precision /
recall. Coordinates are pixels of the image as stored (after EXIF orientation).
``pockets`` labels a pocket tray row by row (as ``tray.pockets`` reports it); its count is
the number of filled and overfilled pockets.
"""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vision_processing.errors import ConfigurationError

LABELS_FILE = "labels.json"

PocketState = Literal["empty", "filled", "overfilled", "fragments"]
HOLDING_PARTS = ("filled", "overfilled")
"""Pocket states counted by ``tray.pockets``."""


class LabelledObject(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = "object"
    bbox: tuple[float, float, float, float] = Field(description="x, y, width, height")


class LabelledImage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str
    count: int | None = Field(default=None, ge=0)
    objects: list[LabelledObject] | None = None
    pockets: list[Annotated[list[PocketState], Field(min_length=1)]] | None = Field(
        default=None, min_length=1, description="Pocket states, row by row."
    )

    @model_validator(mode="after")
    def _has_truth(self) -> Self:
        if self.count is None and self.objects is None and self.pockets is None:
            raise ValueError("give 'count', 'objects' or 'pockets'")
        if self.objects is not None and self.pockets is not None:
            raise ValueError("give 'objects' (parts) or 'pockets', not both")
        if self.pockets is not None and len({len(row) for row in self.pockets}) != 1:
            raise ValueError("every row of 'pockets' must have the same number of pockets")
        derived = self._derived_count()
        if self.count is not None and derived is not None and self.count != derived:
            raise ValueError("'count' differs from the number given by 'objects' or 'pockets'")
        return self

    def _derived_count(self) -> int | None:
        if self.objects is not None:
            return len(self.objects)
        if self.pockets is not None:
            return sum(state in HOLDING_PARTS for row in self.pockets for state in row)
        return None

    @property
    def true_count(self) -> int:
        if self.count is not None:
            return self.count
        derived = self._derived_count()
        assert derived is not None  # guaranteed by _has_truth
        return derived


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
