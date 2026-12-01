import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_processing.errors import ConfigurationError
from vision_processing.evaluation.benchmark import main, run_benchmark
from vision_processing.evaluation.dataset import Dataset
from vision_processing.service import build_service
from vision_processing.settings import Settings

RADIUS = 15
PIPELINE_TEMPLATE = """\
id: {id}
steps:
  - op: segment.threshold@1
    params: {{ method: fixed, value: 127 }}
    outputs: {{ image: mask }}
  - op: {op}
    params: {{ min_area: 50, min_distance: 8 }}
"""
CONTOURS_TEMPLATE = PIPELINE_TEMPLATE.replace(", min_distance: 8", "")


def _scene(centres: list[tuple[int, int]]) -> np.ndarray:
    image = np.full((200, 300), 20, dtype=np.uint8)
    for centre in centres:
        cv2.circle(image, centre, RADIUS, 230, thickness=-1)
    return image


def _box(centre: tuple[int, int]) -> list[float]:
    return [centre[0] - RADIUS, centre[1] - RADIUS, 2 * RADIUS, 2 * RADIUS]


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    scenes = {
        "separate.png": [(50, 50), (150, 50), (250, 50), (100, 140)],
        "touching.png": [(50, 100), (79, 100), (200, 100)],
    }
    root = tmp_path / "dataset"
    root.mkdir()
    labels = []
    for name, centres in scenes.items():
        cv2.imwrite(str(root / name), _scene(centres))
        labels.append({"file": name, "objects": [{"bbox": _box(c)} for c in centres]})
    (root / "labels.json").write_text(json.dumps({"images": labels}), encoding="utf-8")
    return root


@pytest.fixture
def pipelines_dir(tmp_path: Path) -> Path:
    root = tmp_path / "pipelines"
    root.mkdir()
    (root / "contours.yaml").write_text(
        CONTOURS_TEMPLATE.format(id="contours", op="count.contours@1"), encoding="utf-8"
    )
    (root / "peaks.yaml").write_text(
        PIPELINE_TEMPLATE.format(id="peaks", op="count.distance_peaks@1"), encoding="utf-8"
    )
    return root


def test_benchmark_compares_pipelines(dataset_dir: Path, pipelines_dir: Path) -> None:
    service = build_service(Settings(_env_file=None, pipelines_dir=pipelines_dir))

    report = run_benchmark(service, Dataset.load(dataset_dir), ["contours", "peaks"])

    contours, peaks = report.pipelines
    # contours merges the touching pair: 1 short on one of two images.
    assert (contours.count["mae"], contours.count["bias"]) == (0.5, -0.5)
    assert contours.count["exact_accuracy"] == 0.5
    assert contours.detection is not None and contours.detection["recall"] < 1
    # distance peaks splits it: exact counts and every box matched.
    assert (peaks.count["mae"], peaks.count["exact_accuracy"]) == (0.0, 1.0)
    assert peaks.detection is not None and peaks.detection["f1"] == 1.0
    assert peaks.slot == "objects"
    assert peaks.latency is not None and peaks.latency["p95_ms"] > 0
    assert [o.file for o in peaks.per_image] == ["separate.png", "touching.png"]


def test_failed_images_are_reported_not_raised(dataset_dir: Path, pipelines_dir: Path) -> None:
    (dataset_dir / "touching.png").write_bytes(b"corrupt")
    service = build_service(Settings(_env_file=None, pipelines_dir=pipelines_dir))

    report = run_benchmark(service, Dataset.load(dataset_dir), ["peaks"])

    assert report.pipelines[0].failed == 1
    assert report.pipelines[0].per_image[1].error_code == "IMAGE_INVALID"
    assert report.pipelines[0].count["images"] == 1


def test_pipeline_without_counts_is_flagged(dataset_dir: Path, pipelines_dir: Path) -> None:
    (pipelines_dir / "mask-only.yaml").write_text(
        "id: mask-only\nsteps:\n  - op: segment.threshold@1\n", encoding="utf-8"
    )
    service = build_service(Settings(_env_file=None, pipelines_dir=pipelines_dir))

    report = run_benchmark(service, Dataset.load(dataset_dir), ["mask-only"])

    assert {o.error_code for o in report.pipelines[0].per_image} == {"NO_COUNT"}
    assert report.pipelines[0].failed == 2


def test_cli_writes_a_json_report(
    dataset_dir: Path, pipelines_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out" / "report.json"

    code = main(
        [
            "--dataset", str(dataset_dir),
            "--pipeline", "peaks",
            "--pipelines-dir", str(pipelines_dir),
            "--overrides", '{"1": {"min_area": 60}}',
            "--output", str(output),
        ]
    )  # fmt: skip

    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["pipelines"][0]["overrides"] == {"1": {"min_area": 60}}
    assert "peaks" in capsys.readouterr().out


def test_cli_reports_bad_input_with_exit_code(tmp_path: Path, pipelines_dir: Path) -> None:
    assert main(["--dataset", str(tmp_path), "--pipeline", "peaks",
                 "--pipelines-dir", str(pipelines_dir)]) == 2  # fmt: skip


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ({"images": [{"file": "../outside.png", "count": 1}]}, "outside"),
        ({"images": [{"file": "missing.png", "count": 1}]}, "missing"),
        ({"images": [{"file": "a.png"}]}, "schema"),
        (
            {"images": [{"file": "a.png", "count": 2, "objects": [{"bbox": [0, 0, 1, 1]}]}]},
            "schema",
        ),
    ],
)
def test_invalid_datasets_are_rejected(tmp_path: Path, labels: dict, message: str) -> None:
    root = tmp_path / "ds"
    root.mkdir()
    (root / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (tmp_path / "outside.png").write_bytes(b"x")

    with pytest.raises(ConfigurationError, match=message):
        Dataset.load(root)


def test_failed_images_count_as_missed_boxes_and_lower_coverage(
    dataset_dir: Path, pipelines_dir: Path
) -> None:
    (dataset_dir / "touching.png").write_bytes(b"corrupt")
    service = build_service(Settings(_env_file=None, pipelines_dir=pipelines_dir))

    report = run_benchmark(service, Dataset.load(dataset_dir), ["peaks"])

    peaks = report.pipelines[0]
    assert peaks.count["coverage"] == 0.5
    assert peaks.detection is not None
    assert peaks.detection["false_negatives"] == 3  # the 3 boxes of the failed image
    assert peaks.detection["recall"] == pytest.approx(4 / 7, abs=1e-4)


@pytest.mark.parametrize(
    "extra",
    [["--pipeline", "missing"], ["--overrides", "[]"], ["--overrides", '{"1": 5}']],
)
def test_cli_rejects_bad_arguments_with_exit_code(
    dataset_dir: Path, pipelines_dir: Path, extra: list[str]
) -> None:
    args = ["--dataset", str(dataset_dir), "--pipeline", "peaks",
            "--pipelines-dir", str(pipelines_dir), *extra]  # fmt: skip

    assert main(args) == 2


def test_cli_rejects_iou_outside_unit_interval(dataset_dir: Path, pipelines_dir: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--dataset", str(dataset_dir), "--pipeline", "peaks", "--iou", "0"])
