"""labels.json with boxes → COCO splits for training a detector (RF-DETR)."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_processing.errors import ConfigurationError
from vision_processing.evaluation import coco
from vision_processing.evaluation.dataset import Dataset


def write_dataset(root: Path, labels: list[dict]) -> Path:
    root.mkdir(parents=True)
    for entry in labels:
        cv2.imwrite(str(root / entry["file"]), np.zeros((60, 80, 3), np.uint8))
    (root / "labels.json").write_text(json.dumps({"images": labels}), encoding="utf-8")
    return root


def boxed(name: str, *labels: str) -> dict:
    return {
        "file": name,
        "objects": [
            {"label": label, "bbox": [5 + 10 * i, 6, 8, 9]} for i, label in enumerate(labels)
        ],
    }


def read_split(root: Path, split: str) -> dict:
    return json.loads((root / split / coco.ANNOTATIONS_FILE).read_text(encoding="utf-8"))


@pytest.fixture
def ten_images(tmp_path: Path) -> Path:
    return write_dataset(
        tmp_path / "ds", [boxed(f"img_{i}.png", "screw", "bolt") for i in range(10)]
    )


def test_splits_are_sized_and_disjoint(ten_images: Path, tmp_path: Path) -> None:
    out = tmp_path / "coco"

    summary = coco.export_coco(Dataset.load(ten_images), out, valid=0.2, test=0.1, seed=0)

    assert summary.splits == {"train": 7, "valid": 2, "test": 1}
    files = [
        {image["file_name"] for image in read_split(out, split)["images"]}
        for split in ("train", "valid", "test")
    ]
    assert sum(len(f) for f in files) == 10
    assert set.union(*files) == {f"img_{i}.png" for i in range(10)}
    for split, names in zip(("train", "valid", "test"), files, strict=True):
        assert {p.name for p in (out / split).glob("*.png")} == names


def test_split_depends_only_on_the_seed(ten_images: Path, tmp_path: Path) -> None:
    dataset = Dataset.load(ten_images)
    coco.export_coco(dataset, tmp_path / "a", valid=0.3, test=0, seed=7)
    coco.export_coco(dataset, tmp_path / "b", valid=0.3, test=0, seed=7)
    coco.export_coco(dataset, tmp_path / "c", valid=0.3, test=0, seed=8)

    def valid_files(root: Path) -> list[str]:
        return sorted(image["file_name"] for image in read_split(root, "valid")["images"])

    assert valid_files(tmp_path / "a") == valid_files(tmp_path / "b")
    assert valid_files(tmp_path / "a") != valid_files(tmp_path / "c")
    assert not (tmp_path / "a" / "test").exists()


def test_categories_are_contiguous_in_name_order_and_boxes_kept(
    ten_images: Path, tmp_path: Path
) -> None:
    out = tmp_path / "coco"

    summary = coco.export_coco(Dataset.load(ten_images), out, valid=0.2, test=0, seed=0)

    train = read_split(out, "train")
    assert summary.classes == ["bolt", "screw"]
    assert train["categories"] == [
        {"id": 0, "name": "bolt", "supercategory": "none"},
        {"id": 1, "name": "screw", "supercategory": "none"},
    ]
    assert read_split(out, "valid")["categories"] == train["categories"]
    first = train["images"][0]
    assert (first["width"], first["height"]) == (80, 60)
    annotations = [a for a in train["annotations"] if a["image_id"] == first["id"]]
    assert [(a["category_id"], a["bbox"], a["area"], a["iscrowd"]) for a in annotations] == [
        (1, [5, 6, 8, 9], 72, 0),
        (0, [15, 6, 8, 9], 72, 0),
    ]
    assert len({a["id"] for a in train["annotations"]}) == len(train["annotations"])


def test_images_without_boxes_are_skipped_but_empty_ones_kept(tmp_path: Path) -> None:
    root = write_dataset(
        tmp_path / "ds",
        [
            boxed("a.png", "part"),
            boxed("b.png", "part"),
            {"file": "empty.png", "objects": []},  # a labelled background image
            {"file": "counted.png", "count": 3},  # no boxes: cannot train a detector
        ],
    )
    out = tmp_path / "coco"

    summary = coco.export_coco(Dataset.load(root), out, valid=0.34, test=0, seed=0)

    assert summary.skipped == ["counted.png"]
    assert sum(summary.splits.values()) == 3


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ([{"file": "a.png", "count": 1}], "boxes"),
        ([boxed("a.png", "part")], "at least"),  # one image cannot be both trained and validated
    ],
)
def test_unusable_datasets_are_rejected(tmp_path: Path, labels: list[dict], message: str) -> None:
    root = write_dataset(tmp_path / "ds", labels)

    with pytest.raises(ConfigurationError, match=message):
        coco.export_coco(Dataset.load(root), tmp_path / "coco", valid=0.2, test=0, seed=0)


def test_an_existing_output_is_not_overwritten(ten_images: Path, tmp_path: Path) -> None:
    out = tmp_path / "coco"
    out.mkdir()
    (out / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="not empty"):
        coco.export_coco(Dataset.load(ten_images), out, valid=0.2, test=0, seed=0)


def test_cli(ten_images: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "coco"

    code = coco.main(["--dataset", str(ten_images), "--output", str(out), "--valid", "0.2"])

    assert code == 0
    assert "train 8, valid 2" in capsys.readouterr().out
    assert coco.main(["--dataset", str(ten_images), "--output", str(out)]) == 2
    assert coco.main(["--dataset", str(ten_images), "--output", str(tmp_path / "x"),
                      "--valid", "0.7", "--test", "0.4"]) == 2  # fmt: skip
